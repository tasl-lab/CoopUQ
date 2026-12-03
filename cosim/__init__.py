"""Network co-simulation for CoopUQ: Unity3D (robots) <-> ns-3 5G-LENA with Sionna RT channels.

Modules
    frames          Unity <-> Sionna/ns-3 coordinate transform (the only place it is defined)
    geometry        static scene geometry from a Unity build (UnityPy) or from a SceneConfig JSON
    materials       Unity material / object -> ITU radio material mapping
    export_scene    writes the Sionna RT (Mitsuba XML + PLY) scene of a layout
    validate_scene  checks an exported scene against the Unity geometry
    ns3_bridge      starts one ns-3 process per rollout thread and steps it in lockstep with Unity
                    (text protocol over localhost TCP, specified in ns3/coopuq-nr-cosim.cc)
    comm            communication models (perfect / ns3 / fixed / trace), deadlines, ages, epochs, logs
    fusion          the cooperative forecast with per-link ages (drop-in for the runner's ideal fusion)
    ns3/coopuq-nr-cosim.cc   the ns-3 5G-LENA + Sionna RT scenario
    install_ns3.sh  no-root installer of ns-3.49 + nr v5.3 + sionna-rt 1.2.0
"""
