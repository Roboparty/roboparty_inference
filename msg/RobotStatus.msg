# Controller state. A reset in progress is still ENABLED.
string DISABLED=disabled
string ENABLED=enabled
string RESET=reset
string INFERENCE=inference
builtin_interfaces/Time stamp
string state
bool resetting
string active_policy
# Empty when no playback entry is active. A pause preserves the active entry.
string active_entry
string selected_entry
bool switch_pending
# Progress of the active motion or latent in [0, 1]. It is 1 while the final frame is held.
float32 playback_progress
# Valid play targets right now, subject to the running state and transition graph.
string[] executable_entries
bool can_return
