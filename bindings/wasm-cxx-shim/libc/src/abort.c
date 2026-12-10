#include <stdlib.h>

_Noreturn void abort(void) {
    __builtin_trap();
}
