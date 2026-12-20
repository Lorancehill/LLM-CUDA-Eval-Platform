#include <cstdlib>
#include <cstring>
// Process-local mapping for both guarded output files and timed launches.
static int ARM_COUNT;
static int selected[8];
static const char *outputs[8];
static bool select_arms() {
    const char *ids = std::getenv("GEMM_ARMS");
    if (!ids) return false;
    const size_t n = std::strlen(ids);
    if (n != 3 && n != 4 && n != 5 && n != 8) return false;
    bool seen[8] = {};
    for (size_t j = 0; j < n; ++j) {
        int i = ids[j] - '0';
        if (i < 0 || i >= 8 || seen[i]) return false;
        seen[i] = true;
        selected[j] = i;
        outputs[j] = all_outputs[i];
    }
    ARM_COUNT = int(n);
    return true;
}
