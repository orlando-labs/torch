#include "runtime/sputnik_ext.h"

extern "C" const char *sputnik_language_version(void) {
  return SPUTNIK_VERSION;
}
