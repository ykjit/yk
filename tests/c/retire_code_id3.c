// Run-time:
//   env-var: YKD_SERIALISE_COMPILATION=1
//   env-var: YKD_LOG=4
//   stderr:
//     ...
//     yk-execution: enter-jit-code {"trid": "{{entry}}"}
//     yk-execution: deoptimise {"trid": "{{entry}}", "gidx": "{{guard}}"}
//     yk-tracing: start-side-tracing
//     branch
//     yk-tracing: stop-tracing
//     yk-tracing: start-tracing
//     yk-tracing: stop-tracing
//     retire
//     yk-execution: enter-jit-code {"trid": "{{entry}}"}
//     yk-execution: deoptimise {"trid": "{{entry}}", "gidx": "{{guard}}"}
//     yk-tracing: start-side-tracing
//     branch
//     exit

// Check that code retirement of trace T retires couplers targeting T.

#include <stdbool.h>
#include <stdio.h>
#include <yk.h>

int main(void) {
  YkMT *mt = yk_mt_new(NULL);
  yk_mt_hot_threshold_set(mt, 0);
  yk_mt_sidetrace_threshold_set(mt, 1);
  YkLocation entry = yk_location_new();
  YkLocation target = yk_location_new();
  const uint64_t target_id = 1;
  int entry_visits = 0, target_visits = 0;
  bool at_target = false;
  while (entry_visits < 4) {
    yk_mt_control_point(mt, at_target ? &target : &entry);
    if (at_target) {
      yk_promote_code_id(target_id);
      if (++target_visits == 2) {
        yk_retire_code_id(mt, target_id);
        fprintf(stderr, "retire\n", stderr);
        at_target = false;
      }
    } else if (++entry_visits >= 3) {
      fprintf(stderr, "branch\n");
      at_target = true;
    }
  }
  yk_location_drop(target);
  yk_location_drop(entry);
  yk_mt_shutdown(mt);
  fprintf(stderr, "exit\n");
}
