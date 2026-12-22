uint16 OK=0
uint16 INVALID_STATE=1
uint16 BUSY=2
uint16 INVALID_SELECTION=3
uint16 SWITCH_DENIED=4
uint16 CANCELLED=5
uint16 TIMEOUT=6
uint16 MOTOR_OFFLINE=10
uint16 MOTOR_FAULT=11
uint16 JOINT_LIMIT=12
uint16 FALL=13
uint16 INVALID_ACTION=14
uint16 INTERNAL_ERROR=99

builtin_interfaces/Time stamp
string operation
# started, succeeded, failed, timeout or cancelled
string outcome
# False for started and for deadline warnings while a driver call is still outstanding.
bool final_result true
uint16 code
string message
# Same logical names as /joint_states. Empty for non-joint errors.
string[] joints
string state
