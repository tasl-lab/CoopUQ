// CoopUQ <-> ns-3 5G-LENA co-simulation scenario with ray-traced (Sionna RT) channels.
//
// One gNB serves N robots (UEs) in the room exported from the Unity environment
// (cosim/export_scene.py). Robots exchange their cooperative-forecasting messages through an edge
// relay behind the 5G core: robot i -> (NR uplink) -> gNB -> UPF/PGW -> relay -> PGW -> gNB ->
// (NR downlink) -> robot j, for every peer j. The relay forwards fragment by fragment (cut-through).
//
// The program is stepped in lockstep by the Python bridge (cosim/ns3_bridge.py) over a TCP socket:
//     STEP <t_end_ns> <n_ue> <n_msg>
//     U <ue> <X> <Y> <Z>                       (n_ue lines; positions in the Sionna/ns-3 frame, m)
//     M <src> <epoch> <seq> <bytes> <t_send_ns> <dst_mask>   (n_msg lines)
//     END
// ns-3 moves the UEs at the current time, invalidates the ray-traced channels of the UEs that
// moved more than --rtMoveThreshold, schedules the messages and runs until t_end, then answers
//     OK <now_ns> <n_deliveries> <n_ue> <wall_ms> <n_raytrace> <raytrace_ms>
//     D <src> <dst> <epoch> <seq> <t_rx_ns> <bytes>                      (message fully received)
//     L <ue> <ul_bytes> <dl_bytes> <dl_sinr_db> <ul_sinr_db> <dl_tb> <dl_tb_err> <ul_tb> <ul_tb_err>
//       <dl_mcs> <ul_mcs> <ul_backlog_bytes>                             (per UE, this step)
//     END
// and CLOSE ends the program. All times are ns-3 simulated times (ns); the bridge maps Unity step k
// to t = T0 + k * 0.2 s.
//
// Channel: ns3::SionnaRtSpectrumPropagationLossModel (ns-3 >= 3.48, spectrum module) with the
// subclass CoopUqSionnaRtChannelModel below, which (a) keeps the Sionna scene loaded instead of
// re-parsing the XML for every link and (b) recomputes the paths of a link when one of its ends
// moved, instead of on a fixed timer. No other path loss model is added: the Sionna CIR already
// contains the path gain. UE-UE links are filtered out (NrChannelHelper::SIDELINK filter), since
// UEs only talk to the gNB.

#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/sionna-rt-channel-model.h"
#include "ns3/sionna-rt-spectrum-propagation-loss-model.h"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <netinet/in.h>
#include <set>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

using namespace ns3;
namespace py = pybind11;

NS_LOG_COMPONENT_DEFINE("CoopUqNrCosim");

// ------------------------------------------------------------------------------------------------
// Sionna RT channel model with a persistent scene and movement-triggered updates
//
// The helpers of ns3::SionnaRtChannelModel that take pybind11 types (LoadScene, CalculatePaths,
// CalculateCirFromPaths, ...) are not exported from libns3-spectrum (pybind11 declares its namespace
// with hidden visibility), so the ones needed here are re-implemented below, following
// src/spectrum/model/sionna-rt-channel-model.cc of ns-3.49 (CTTC, GPL-2.0-only).

class CoopUqSionnaRtChannelModel : public SionnaRtChannelModel
{
  public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::CoopUqSionnaRtChannelModel")
                                .SetParent<SionnaRtChannelModel>()
                                .SetGroupName("Spectrum")
                                .AddConstructor<CoopUqSionnaRtChannelModel>();
        return tid;
    }

    Ptr<ChannelMatrix> GetNewChannel(py::object paths,
                                     const Ptr<const MobilityModel> sMob,
                                     const Ptr<const MobilityModel> uMob,
                                     Ptr<const PhasedArrayModel> sAntenna,
                                     Ptr<const PhasedArrayModel> uAntenna) const override
    {
        return CreateNewMatrixChannel(Cir(paths), sMob, uMob, sAntenna, uAntenna);
    }

    Ptr<const ChannelMatrix> GetChannel(Ptr<const MobilityModel> aMob,
                                        Ptr<const MobilityModel> bMob,
                                        Ptr<const PhasedArrayModel> aAntenna,
                                        Ptr<const PhasedArrayModel> bAntenna) override
    {
        uint64_t key = GetKey(aAntenna->GetId(), bAntenna->GetId());
        auto it = m_channelMatrixMap.find(key);
        if (it != m_channelMatrixMap.end() && !AntennaSetupChanged(aAntenna, bAntenna, it->second))
        {
            return it->second;
        }
        auto t0 = std::chrono::steady_clock::now();
        py::module_ rt = py::module_::import("sionna.rt");
        if (!m_scene)
        {
            const std::string& xml = m_sceneConfigs.sceneName;
            m_scene = rt.attr("load_scene")(xml, py::arg("merge_shapes") = m_sceneConfigs.mergeShapes);
        }
        py::object scene = m_scene;
        for (const char* n : {"tx", "rx"})
        {
            if (!scene.attr("get")(n).is_none())
            {
                scene.attr("remove")(n);
            }
        }
        scene.attr("tx_array") = Array(rt, aAntenna);
        scene.attr("rx_array") = Array(rt, bAntenna);
        Vector pa = aMob->GetPosition();
        Vector pb = bMob->GetPosition();
        auto upaA = DynamicCast<const UniformPlanarArray>(aAntenna);
        auto upaB = DynamicCast<const UniformPlanarArray>(bAntenna);
        py::object tx = rt.attr("Transmitter")(
            py::arg("name") = "tx",
            py::arg("position") = py::make_tuple(pa.x, pa.y, pa.z),
            py::arg("orientation") = py::make_tuple(upaA ? upaA->GetAlpha() : 0.0,
                                                    upaA ? upaA->GetBeta() : 0.0,
                                                    0.0));
        py::object rx = rt.attr("Receiver")(
            py::arg("name") = "rx",
            py::arg("position") = py::make_tuple(pb.x, pb.y, pb.z),
            py::arg("orientation") = py::make_tuple(upaB ? upaB->GetAlpha() : 0.0,
                                                    upaB ? upaB->GetBeta() : 0.0,
                                                    0.0));
        scene.attr("add")(tx);
        scene.attr("add")(rx);
        scene.attr("frequency") = GetFrequency();
        const auto& c = m_RtPathSolverConfig;
        py::object paths = rt.attr("PathSolver")()(py::arg("scene") = scene,
                                                   py::arg("max_depth") = c.maxDepth,
                                                   py::arg("los") = c.los,
                                                   py::arg("specular_reflection") = c.specularReflection,
                                                   py::arg("diffuse_reflection") = c.diffuseReflection,
                                                   py::arg("refraction") = c.refraction,
                                                   py::arg("diffraction") = c.diffraction,
                                                   py::arg("edge_diffraction") = c.edgeDiffraction,
                                                   py::arg("synthetic_array") = c.syntheticArray,
                                                   py::arg("seed") = c.seed);

        Ptr<ChannelMatrix> channelMatrix = GetNewChannel(paths, aMob, bMob, aAntenna, bAntenna);
        channelMatrix->m_antennaPair = std::make_pair(aAntenna->GetId(), bAntenna->GetId());
        m_channelMatrixMap[key] = channelMatrix;
        uint32_t na = aMob->GetObject<Node>()->GetId();
        uint32_t nb = bMob->GetObject<Node>()->GetId();
        m_channelParamsMap[GetKey(na, nb)] = Params(paths, aMob, bMob);

        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        m_numRt++;
        m_rtMs += ms;
        m_lastPaths[GetKey(na, nb)] = channelMatrix->m_channel.GetNumPages();
        return channelMatrix;
    }

    /// drop the cached channels of every link that has one end in `nodes`
    void InvalidateNodes(const std::set<uint32_t>& nodes)
    {
        for (auto it = m_channelMatrixMap.begin(); it != m_channelMatrixMap.end();)
        {
            if (nodes.count(it->second->m_nodeIds.first) || nodes.count(it->second->m_nodeIds.second))
            {
                it = m_channelMatrixMap.erase(it);
            }
            else
            {
                ++it;
            }
        }
        for (auto it = m_channelParamsMap.begin(); it != m_channelParamsMap.end();)
        {
            if (nodes.count(it->second->m_nodeIds.first) || nodes.count(it->second->m_nodeIds.second))
            {
                it = m_channelParamsMap.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    uint32_t m_numRt{0};
    double m_rtMs{0};
    std::map<uint64_t, size_t> m_lastPaths;

  private:
    py::object m_scene;

    py::object Array(const py::module_& rt, Ptr<const PhasedArrayModel> antenna) const
    {
        auto upa = DynamicCast<const UniformPlanarArray>(antenna);
        if (!upa)
        {
            return rt.attr("PlanarArray")(py::arg("num_rows") = 1,
                                          py::arg("num_cols") = 1,
                                          py::arg("pattern") = "iso",
                                          py::arg("polarization") = "V");
        }
        return rt.attr("PlanarArray")(
            py::arg("num_rows") = upa->GetNumRows(),
            py::arg("num_cols") = upa->GetNumColumns(),
            py::arg("vertical_spacing") = upa->GetAntennaVerticalSpacing(),
            py::arg("horizontal_spacing") = upa->GetAntennaHorizontalSpacing(),
            py::arg("pattern") = GetAntennaElementPattern(upa->GetAntennaElement()),
            py::arg("polarization") =
                GetPolarizationFromPolSlantAngle(upa->GetPolSlant(), upa->GetNumPols()));
    }

    // CIR a[rx, rx_ant, tx, tx_ant, path, time] -> H(u, s, path)
    Complex3DVector Cir(const py::object& paths) const
    {
        py::module_ np = py::module_::import("numpy");
        py::tuple cir = paths.attr("cir")(py::arg("normalize_delays") = m_normalizeDelays,
                                          py::arg("out_type") = "numpy");
        py::array a = np.attr("ascontiguousarray")(cir[0], py::arg("dtype") = np.attr("complex128"));
        py::buffer_info info = a.request();
        auto* data = static_cast<std::complex<double>*>(info.ptr);
        Complex3DVector h(info.shape[1], info.shape[3], info.shape[4]);
        for (size_t c = 0; c < h.GetNumPages(); c++)
        {
            for (size_t r = 0; r < h.GetNumRows(); r++)
            {
                for (size_t s = 0; s < h.GetNumCols(); s++)
                {
                    h(r, s, c) = data[(c * h.GetNumRows() + r) * h.GetNumCols() + s];
                }
            }
        }
        return h;
    }

    // first `n` values of a [.., .., paths] (synthetic array) or [.., .., .., .., paths] array
    std::vector<double> PerPath(const py::object& arr) const
    {
        py::module_ np = py::module_::import("numpy");
        py::array x = np.attr("ascontiguousarray")(arr, py::arg("dtype") = np.attr("float64"));
        py::buffer_info info = x.request();
        auto* data = static_cast<double*>(info.ptr);
        size_t n = m_RtPathSolverConfig.syntheticArray ? info.shape[2] : info.shape[4];
        return std::vector<double>(data, data + n);
    }

    Ptr<SionnaRtChannelParams> Params(const py::object& paths,
                                      Ptr<const MobilityModel> aMob,
                                      Ptr<const MobilityModel> bMob) const
    {
        auto p = Create<SionnaRtChannelParams>();
        p->m_nodeIds = std::make_pair(aMob->GetObject<Node>()->GetId(), bMob->GetObject<Node>()->GetId());
        p->m_generatedTime = Simulator::Now();
        py::tuple cir = paths.attr("cir")(py::arg("normalize_delays") = m_normalizeDelays,
                                          py::arg("out_type") = "numpy");
        auto tau = PerPath(cir[1]);
        p->m_delay = DoubleVector(tau.begin(), tau.end());
        p->m_doppler = PerPath(paths.attr("doppler"));
        p->m_angle.clear();
        for (const char* n : {"phi_r", "theta_r", "phi_t", "theta_t"}) // AOA, ZOA, AOD, ZOD
        {
            // Sionna RT returns radians; MatrixBasedChannelModel::ChannelParams::m_angle is in
            // degrees (the 3GPP model and the DEG2RAD in the sin/cos cache below assume degrees).
            // ns-3.49's SionnaRtChannelModel stores the radians unchanged; with the static UEs used
            // here the angles only enter the (zero) Doppler term, but we keep the units right.
            auto v = PerPath(paths.attr(n));
            for (auto& x : v)
            {
                x *= 180.0 / M_PI;
            }
            p->m_angle.emplace_back(v.begin(), v.end());
        }
        p->m_cachedAngleSincos.resize(p->m_angle.size());
        for (size_t d = 0; d < p->m_angle.size(); d++)
        {
            p->m_cachedAngleSincos[d].resize(p->m_angle[d].size());
            for (size_t c = 0; c < p->m_angle[d].size(); c++)
            {
                double r = p->m_angle[d][c] * M_PI / 180.0;
                p->m_cachedAngleSincos[d][c] = {std::sin(r), std::cos(r)};
            }
        }
        return p;
    }
};

NS_OBJECT_ENSURE_REGISTERED(CoopUqSionnaRtChannelModel);

// ------------------------------------------------------------------------------------------------
// fragment header of a cooperative-forecasting message

class CoopUqHeader : public Header
{
  public:
    uint16_t src{0};
    uint16_t epoch{0};
    uint32_t seq{0};
    uint32_t fragIdx{0};
    uint32_t nFrags{0};
    uint32_t dstMask{0};
    uint32_t msgBytes{0};

    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("ns3::CoopUqHeader").SetParent<Header>().AddConstructor<CoopUqHeader>();
        return tid;
    }

    TypeId GetInstanceTypeId() const override
    {
        return GetTypeId();
    }

    uint32_t GetSerializedSize() const override
    {
        return 24;
    }

    void Serialize(Buffer::Iterator i) const override
    {
        i.WriteHtonU16(src);
        i.WriteHtonU16(epoch);
        i.WriteHtonU32(seq);
        i.WriteHtonU32(fragIdx);
        i.WriteHtonU32(nFrags);
        i.WriteHtonU32(dstMask);
        i.WriteHtonU32(msgBytes);
    }

    uint32_t Deserialize(Buffer::Iterator i) override
    {
        src = i.ReadNtohU16();
        epoch = i.ReadNtohU16();
        seq = i.ReadNtohU32();
        fragIdx = i.ReadNtohU32();
        nFrags = i.ReadNtohU32();
        dstMask = i.ReadNtohU32();
        msgBytes = i.ReadNtohU32();
        return 24;
    }

    void Print(std::ostream& os) const override
    {
        os << "src=" << src << " seq=" << seq << " frag=" << fragIdx << "/" << nFrags;
    }
};

// ------------------------------------------------------------------------------------------------
// global state of the scenario

static const uint16_t RELAY_PORT = 9000;
static const uint16_t UE_PORT = 9001;

struct UeStats
{
    uint64_t ulBytes{0}, dlBytes{0};
    double dlSinrSum{0}, ulSinrSum{0};
    uint32_t dlSinrN{0}, ulSinrN{0};
    uint32_t dlTb{0}, dlErr{0}, ulTb{0}, ulErr{0};
    double dlMcsSum{0}, ulMcsSum{0};
};

struct Delivery
{
    uint32_t src, dst, epoch, seq, bytes;
    int64_t tRx;
};

static NodeContainer g_ueNodes;
static NetDeviceContainer g_ueDevs;
static std::vector<Ipv4Address> g_ueAddr;
static std::vector<Ptr<Socket>> g_ueTx;
static Ptr<Socket> g_relaySock;
static Ipv4Address g_relayAddr;
static std::vector<UeStats> g_stats;
static std::vector<uint64_t> g_ulSent; // UDP payload bytes handed to the UE socket (cumulative)
static std::vector<uint64_t> g_ulRecv; // received at the relay (cumulative)
static std::vector<Delivery> g_deliveries;
static uint32_t g_fragSize = 1400;
// reassembly: (dst, src, epoch, seq) -> fragments received
static std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, std::pair<uint32_t, Time>> g_reasm;

static void
SendMessage(uint32_t src, uint32_t epoch, uint32_t seq, uint32_t bytes, uint32_t dstMask)
{
    uint32_t payload = g_fragSize - 24;
    uint32_t n = std::max<uint32_t>(1, (bytes + payload - 1) / payload);
    for (uint32_t f = 0; f < n; ++f)
    {
        uint32_t len = (f + 1 < n) ? payload : bytes - payload * (n - 1);
        Ptr<Packet> p = Create<Packet>(std::max<uint32_t>(len, 1));
        CoopUqHeader h;
        h.src = src;
        h.epoch = epoch;
        h.seq = seq;
        h.fragIdx = f;
        h.nFrags = n;
        h.dstMask = dstMask;
        h.msgBytes = bytes;
        p->AddHeader(h);
        g_ulSent[src] += p->GetSize();
        g_ueTx[src]->SendTo(p, 0, InetSocketAddress(g_relayAddr, RELAY_PORT));
    }
}

static void
RelayRx(Ptr<Socket> s)
{
    Address from;
    Ptr<Packet> p;
    while ((p = s->RecvFrom(from)))
    {
        CoopUqHeader h;
        p->PeekHeader(h);
        if (h.src < g_stats.size())
        {
            g_stats[h.src].ulBytes += p->GetSize();
            g_ulRecv[h.src] += p->GetSize();
        }
        for (uint32_t d = 0; d < g_ueAddr.size(); ++d)
        {
            if ((h.dstMask >> d) & 1u)
            {
                s->SendTo(p->Copy(), 0, InetSocketAddress(g_ueAddr[d], UE_PORT));
            }
        }
    }
}

static void
UeRx(uint32_t ue, Ptr<Socket> s)
{
    Address from;
    Ptr<Packet> p;
    while ((p = s->RecvFrom(from)))
    {
        CoopUqHeader h;
        p->PeekHeader(h);
        g_stats[ue].dlBytes += p->GetSize();
        auto key = std::make_tuple(ue, (uint32_t)h.src, (uint32_t)h.epoch, h.seq);
        auto& e = g_reasm[key];
        if (e.first == 0)
        {
            e.second = Simulator::Now();
        }
        e.first++;
        if (e.first == h.nFrags)
        {
            g_deliveries.push_back(
                {h.src, ue, h.epoch, h.seq, h.msgBytes, Simulator::Now().GetNanoSeconds()});
            g_reasm.erase(key);
        }
    }
}

static void
UeRxTrace(uint32_t ue, RxPacketTraceParams p)
{
    auto& s = g_stats[ue];
    if (p.m_sinr > 0)
    {
        s.dlSinrSum += 10 * std::log10(p.m_sinr);
        s.dlSinrN++;
    }
    s.dlTb++;
    s.dlErr += p.m_corrupt ? 1 : 0;
    s.dlMcsSum += p.m_mcs;
}

static void
GnbRxTrace(RxPacketTraceParams p)
{
    for (uint32_t i = 0; i < g_ueDevs.GetN(); ++i)
    {
        auto rrc = g_ueDevs.Get(i)->GetObject<NrUeNetDevice>()->GetRrc();
        if (rrc && rrc->GetRnti() == p.m_rnti)
        {
            auto& s = g_stats[i];
            if (p.m_sinr > 0)
            {
                s.ulSinrSum += 10 * std::log10(p.m_sinr);
                s.ulSinrN++;
            }
            s.ulTb++;
            s.ulErr += p.m_corrupt ? 1 : 0;
            s.ulMcsSum += p.m_mcs;
            return;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// TCP control socket

static int
OpenServer(uint16_t port, uint16_t& bound)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port);
    NS_ABORT_MSG_IF(bind(fd, (sockaddr*)&a, sizeof(a)) < 0, "cannot bind control port " << port);
    NS_ABORT_MSG_IF(listen(fd, 1) < 0, "listen failed");
    socklen_t len = sizeof(a);
    getsockname(fd, (sockaddr*)&a, &len);
    bound = ntohs(a.sin_port);
    return fd;
}

static void
WriteAll(int fd, const std::string& s)
{
    size_t off = 0;
    while (off < s.size())
    {
        ssize_t n = send(fd, s.data() + off, s.size() - off, 0);
        NS_ABORT_MSG_IF(n <= 0, "control socket closed");
        off += n;
    }
}

static std::string
Fmt(double v)
{
    if (!std::isfinite(v))
    {
        return "nan";
    }
    std::ostringstream o;
    o.precision(6);
    o << v;
    return o.str();
}

int
main(int argc, char* argv[])
{
    py::scoped_interpreter guard{}; // Sionna RT runs in this embedded interpreter

    std::string scene;
    uint32_t numUes = 3;
    double gnbX = 0, gnbY = 0, gnbZ = 2.5; // Sionna/ns-3 frame (z up)
    double frequency = 3.5e9;
    double bandwidth = 100e6;
    uint16_t numerology = 1;
    double gnbTxPower = 30; // dBm
    double ueTxPower = 23;  // dBm
    std::string pattern = "DL|DL|DL|F|UL|";
    std::string rlc = "AM";
    std::string scheduler = "ns3::NrMacSchedulerOfdmaPF";
    uint32_t gnbRows = 2, gnbCols = 2;
    int maxDepth = 2;
    bool specular = true, diffuse = false, refraction = true, diffraction = false;
    double moveThreshold = 0.05;
    double t0 = 0.5;
    double relayDelayMs = 0.5;
    uint16_t port = 0;
    uint32_t seed = 1, run = 1;
    double maxPaths = 500;

    CommandLine cmd(__FILE__);
    cmd.AddValue("scene", "Sionna RT scene XML (cosim/scenes/<layout>/<layout>.xml)", scene);
    cmd.AddValue("numUes", "number of robots", numUes);
    cmd.AddValue("gnbX", "gNB x (Sionna frame = Unity x), m", gnbX);
    cmd.AddValue("gnbY", "gNB y (Sionna frame = Unity z), m", gnbY);
    cmd.AddValue("gnbZ", "gNB height (Sionna frame = Unity y), m", gnbZ);
    cmd.AddValue("frequency", "carrier frequency (Hz)", frequency);
    cmd.AddValue("bandwidth", "channel bandwidth (Hz)", bandwidth);
    cmd.AddValue("numerology", "NR numerology mu (SCS = 15 * 2^mu kHz)", numerology);
    cmd.AddValue("gnbTxPower", "gNB transmit power (dBm)", gnbTxPower);
    cmd.AddValue("ueTxPower", "UE transmit power (dBm)", ueTxPower);
    cmd.AddValue("tddPattern", "TDD pattern, e.g. DL|DL|DL|F|UL|", pattern);
    cmd.AddValue("rlc", "RLC mode for all bearers: AM or UM", rlc);
    cmd.AddValue("scheduler", "MAC scheduler TypeId", scheduler);
    cmd.AddValue("gnbRows", "gNB UPA rows", gnbRows);
    cmd.AddValue("gnbCols", "gNB UPA columns", gnbCols);
    cmd.AddValue("maxDepth", "Sionna RT maximum interaction depth", maxDepth);
    cmd.AddValue("specular", "Sionna RT specular reflections", specular);
    cmd.AddValue("diffuse", "Sionna RT diffuse reflections", diffuse);
    cmd.AddValue("refraction", "Sionna RT refraction (transmission through walls)", refraction);
    cmd.AddValue("diffraction", "Sionna RT diffraction", diffraction);
    cmd.AddValue("maxPaths", "maximum number of paths per link", maxPaths);
    cmd.AddValue("rtMoveThreshold", "re-trace a link when an end moved more than this (m)", moveThreshold);
    cmd.AddValue("t0", "simulated time of Unity step 0 (s); before it the UEs attach", t0);
    cmd.AddValue("relayDelayMs", "one-way delay PGW <-> edge relay (ms)", relayDelayMs);
    cmd.AddValue("fragSize", "UDP payload per fragment incl. 24 B header (B)", g_fragSize);
    cmd.AddValue("port", "TCP control port on 127.0.0.1 (0 = any free port)", port);
    cmd.AddValue("seed", "ns-3 RNG seed", seed);
    cmd.AddValue("run", "ns-3 RNG run", run);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_IF(scene.empty(), "--scene is required");
    NS_ABORT_MSG_IF(numUes == 0 || numUes > 32, "1..32 UEs supported");

    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(run);

    // big messages: unlimited RLC buffers (0 = unlimited)
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(0));
    Config::SetDefault("ns3::NrRlcAm::MaxTxBufferSize", UintegerValue(0));
    Config::SetDefault("ns3::NrGnbRrc::QosFlowToRlcMapping",
                       StringValue(rlc == "UM" ? "RlcUmAlways" : "RlcAmAlways"));
    Config::SetDefault("ns3::SionnaRtChannelModel::Scenario", StringValue(scene));
    Config::SetDefault("ns3::SionnaRtChannelModel::UpdatePeriod", TimeValue(Seconds(0)));
    Config::SetDefault("ns3::SionnaRtChannelModel::MaxNumberOfPaths", DoubleValue(maxPaths));
    Config::SetDefault("ns3::SionnaRtSpectrumPropagationLossModel::ChannelModel",
                       StringValue("ns3::CoopUqSionnaRtChannelModel"));

    // nodes and positions (UEs start on a small circle; the first STEP moves them)
    NodeContainer gnbNodes;
    gnbNodes.Create(1);
    g_ueNodes.Create(numUes);
    MobilityHelper mob;
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(gnbNodes);
    mob.Install(g_ueNodes);
    gnbNodes.Get(0)->GetObject<MobilityModel>()->SetPosition(Vector(gnbX, gnbY, gnbZ));
    for (uint32_t i = 0; i < numUes; ++i)
    {
        double a = 2 * M_PI * i / numUes;
        g_ueNodes.Get(i)->GetObject<MobilityModel>()->SetPosition(
            Vector(gnbX + 1.5 * std::cos(a), gnbY + 1.5 * std::sin(a), 1.0));
    }

    // NR
    Ptr<NrPointToPointEpcHelper> epc = CreateObject<NrPointToPointEpcHelper>();
    epc->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));
    Ptr<IdealBeamformingHelper> bf = CreateObject<IdealBeamformingHelper>();
    bf->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    Ptr<NrHelper> nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(bf);
    nr->SetEpcHelper(epc);

    CcBwpCreator ccBwpCreator;
    CcBwpCreator::SimpleOperationBandConf bandConf(frequency, bandwidth, 1);
    OperationBandInfo band = ccBwpCreator.CreateOperationBandContiguousCc(bandConf);
    Ptr<NrChannelHelper> ch = CreateObject<NrChannelHelper>();
    ch->SetAttribute("ChannelModel", StringValue("SionnaRT"));
    ch->SetAttribute("AddFilters", UintegerValue(NrChannelHelper::CSIRS | NrChannelHelper::SIDELINK));
    ch->ConfigureSpectrumFactory(SionnaRtSpectrumPropagationLossModel::GetTypeId());
    ch->AssignChannelsToBands({band}, NrChannelHelper::INIT_FADING);
    BandwidthPartInfoPtrVector allBwps = CcBwpCreator::GetAllBwps({band});

    SionnaRtChannelModel::RtPathSolverConfig rtCfg;
    rtCfg.maxDepth = maxDepth;
    rtCfg.los = true;
    rtCfg.specularReflection = specular;
    rtCfg.diffuseReflection = diffuse;
    rtCfg.refraction = refraction;
    rtCfg.diffraction = diffraction;
    rtCfg.edgeDiffraction = false;
    rtCfg.syntheticArray = true;
    rtCfg.seed = static_cast<int>(seed);
    std::vector<Ptr<CoopUqSionnaRtChannelModel>> rtModels;
    for (const auto& bwp : allBwps)
    {
        auto pa = bwp.get()->GetChannel()->GetPhasedArraySpectrumPropagationLossModel();
        auto s = DynamicCast<SionnaRtSpectrumPropagationLossModel>(pa);
        NS_ABORT_MSG_IF(!s, "Sionna RT spectrum model not installed");
        s->SetRtPathSolverConfig(rtCfg);
        auto m = DynamicCast<CoopUqSionnaRtChannelModel>(s->GetChannelModel());
        NS_ABORT_MSG_IF(!m, "CoopUqSionnaRtChannelModel not installed");
        rtModels.push_back(m);
    }

    nr->SetSchedulerTypeId(TypeId::LookupByName(scheduler));
    nr->SetGnbPhyAttribute("Numerology", UintegerValue(numerology));
    nr->SetGnbPhyAttribute("TxPower", DoubleValue(gnbTxPower));
    nr->SetGnbPhyAttribute("Pattern", StringValue(pattern));
    nr->SetUePhyAttribute("TxPower", DoubleValue(ueTxPower));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(gnbRows));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(gnbCols));
    nr->SetGnbAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetUeAntennaAttribute("NumRows", UintegerValue(1));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(1));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));

    NetDeviceContainer gnbDevs = nr->InstallGnbDevice(gnbNodes, allBwps);
    g_ueDevs = nr->InstallUeDevice(g_ueNodes, allBwps);
    int64_t stream = 1;
    stream += nr->AssignStreams(gnbDevs, stream);
    stream += nr->AssignStreams(g_ueDevs, stream);

    // core + edge relay
    auto [relay, relayAddr] = epc->SetupRemoteHost("100Gb/s", 2500, MilliSeconds(relayDelayMs));
    g_relayAddr = relayAddr;
    InternetStackHelper internet;
    internet.Install(g_ueNodes);
    Ipv4InterfaceContainer ueIf = epc->AssignUeIpv4Address(g_ueDevs);
    Ipv4StaticRoutingHelper routing;
    for (uint32_t i = 0; i < numUes; ++i)
    {
        auto r = routing.GetStaticRouting(g_ueNodes.Get(i)->GetObject<Ipv4>());
        r->SetDefaultRoute(epc->GetUeDefaultGatewayAddress(), 1);
        g_ueAddr.push_back(ueIf.GetAddress(i));
    }
    for (uint32_t i = 0; i < numUes; ++i)
    {
        nr->AttachToGnb(g_ueDevs.Get(i), gnbDevs.Get(0));
    }

    // sockets
    g_stats.resize(numUes);
    g_ulSent.assign(numUes, 0);
    g_ulRecv.assign(numUes, 0);
    g_relaySock = Socket::CreateSocket(relay, UdpSocketFactory::GetTypeId());
    g_relaySock->Bind(InetSocketAddress(Ipv4Address::GetAny(), RELAY_PORT));
    g_relaySock->SetRecvCallback(MakeCallback(&RelayRx));
    for (uint32_t i = 0; i < numUes; ++i)
    {
        Ptr<Socket> rx = Socket::CreateSocket(g_ueNodes.Get(i), UdpSocketFactory::GetTypeId());
        rx->Bind(InetSocketAddress(Ipv4Address::GetAny(), UE_PORT));
        rx->SetRecvCallback(MakeBoundCallback(&UeRx, i));
        Ptr<Socket> tx = Socket::CreateSocket(g_ueNodes.Get(i), UdpSocketFactory::GetTypeId());
        tx->Bind();
        g_ueTx.push_back(tx);
        NrHelper::GetUePhy(g_ueDevs.Get(i), 0)
            ->GetSpectrumPhy()
            ->TraceConnectWithoutContext("RxPacketTraceUe", MakeBoundCallback(&UeRxTrace, i));
    }
    NrHelper::GetGnbPhy(gnbDevs.Get(0), 0)
        ->GetSpectrumPhy()
        ->TraceConnectWithoutContext("RxPacketTraceGnb", MakeCallback(&GnbRxTrace));

    // attach / warm up until Unity step 0
    auto wall0 = std::chrono::steady_clock::now();
    Simulator::Stop(Seconds(t0));
    Simulator::Run();
    double warmMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();

    uint16_t bound = 0;
    int srv = OpenServer(port, bound);
    std::cout << "COOPUQ_READY port=" << bound << " t0_ns=" << Simulator::Now().GetNanoSeconds()
              << " slot_ns=" << (1000000 >> numerology) << " warmup_ms=" << warmMs
              << " raytraces=" << rtModels[0]->m_numRt << std::endl;
    int fd = accept(srv, nullptr, nullptr);
    NS_ABORT_MSG_IF(fd < 0, "accept failed");
    FILE* in = fdopen(fd, "r");

    char* line = nullptr;
    size_t cap = 0;
    while (getline(&line, &cap, in) > 0)
    {
        std::istringstream hdr(line);
        std::string c;
        hdr >> c;
        if (c == "CLOSE")
        {
            WriteAll(fd, "BYE\n");
            break;
        }
        if (c == "PING")
        {
            WriteAll(fd, "PONG " + std::to_string(Simulator::Now().GetNanoSeconds()) + "\n");
            continue;
        }
        NS_ABORT_MSG_IF(c != "STEP", "unknown command " << c);
        int64_t tEnd;
        uint32_t nU, nM;
        hdr >> tEnd >> nU >> nM;
        auto w0 = std::chrono::steady_clock::now();
        uint32_t rt0 = rtModels[0]->m_numRt;
        double rtMs0 = rtModels[0]->m_rtMs;
        std::set<uint32_t> moved;
        for (uint32_t k = 0; k < nU + nM + 1; ++k)
        {
            NS_ABORT_MSG_IF(getline(&line, &cap, in) <= 0, "truncated STEP");
            std::istringstream ls(line);
            std::string t;
            ls >> t;
            if (t == "U")
            {
                uint32_t u;
                double x, y, z;
                ls >> u >> x >> y >> z;
                NS_ABORT_MSG_IF(u >= numUes, "bad UE index");
                auto mm = g_ueNodes.Get(u)->GetObject<MobilityModel>();
                Vector old = mm->GetPosition();
                Vector nw(x, y, z);
                if (CalculateDistance(old, nw) > moveThreshold)
                {
                    mm->SetPosition(nw);
                    moved.insert(g_ueNodes.Get(u)->GetId());
                }
            }
            else if (t == "M")
            {
                uint32_t src, epoch, seq, bytes, mask;
                int64_t tSend;
                ls >> src >> epoch >> seq >> bytes >> tSend >> mask;
                NS_ABORT_MSG_IF(src >= numUes, "bad source");
                Time at = std::max(Seconds(0), NanoSeconds(tSend) - Simulator::Now());
                Simulator::Schedule(at, &SendMessage, src, epoch, seq, bytes, mask);
            }
            else if (t == "END")
            {
                break;
            }
        }
        for (auto& m : rtModels)
        {
            m->InvalidateNodes(moved);
        }
        for (auto& s : g_stats)
        {
            s = UeStats();
        }
        g_deliveries.clear();
        Time until = NanoSeconds(tEnd) - Simulator::Now();
        if (until.IsStrictlyPositive())
        {
            Simulator::Stop(until);
            Simulator::Run();
        }
        double wallMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        std::ostringstream o;
        o << "OK " << Simulator::Now().GetNanoSeconds() << " " << g_deliveries.size() << " "
          << numUes << " " << Fmt(wallMs) << " " << (rtModels[0]->m_numRt - rt0) << " "
          << Fmt(rtModels[0]->m_rtMs - rtMs0) << "\n";
        for (auto& d : g_deliveries)
        {
            o << "D " << d.src << " " << d.dst << " " << d.epoch << " " << d.seq << " " << d.tRx
              << " " << d.bytes << "\n";
        }
        for (uint32_t i = 0; i < numUes; ++i)
        {
            auto& s = g_stats[i];
            o << "L " << i << " " << s.ulBytes << " " << s.dlBytes << " "
              << Fmt(s.dlSinrN ? s.dlSinrSum / s.dlSinrN : NAN) << " "
              << Fmt(s.ulSinrN ? s.ulSinrSum / s.ulSinrN : NAN) << " " << s.dlTb << " " << s.dlErr
              << " " << s.ulTb << " " << s.ulErr << " " << Fmt(s.dlTb ? s.dlMcsSum / s.dlTb : NAN)
              << " " << Fmt(s.ulTb ? s.ulMcsSum / s.ulTb : NAN) << " "
              << (g_ulSent[i] - g_ulRecv[i]) << "\n";
        }
        o << "END\n";
        WriteAll(fd, o.str());
        // forget reassembly state of messages older than 10 s
        for (auto it = g_reasm.begin(); it != g_reasm.end();)
        {
            if (Simulator::Now() - it->second.second > Seconds(10))
            {
                it = g_reasm.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }
    free(line);
    close(fd);
    close(srv);
    Simulator::Destroy();
    return 0;
}
