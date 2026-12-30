string name
string model
# Other policies reachable by a direct switch.
string[] transitions
# Command limits in [vx_min, vx_max, vy_min, vy_max, yaw_min, yaw_max] (m/s, rad/s).
float64[] clip_cmd
