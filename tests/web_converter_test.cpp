#include "input/web_converter.hpp"

// Keep these behavioural checks active in Release builds (the board default).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>

int main() {
  assert(file2md::LooksLikeWebChallenge(
      "<html><script "
      "src='/cdn-cgi/challenge-platform/h/b/orchestrate'></script></html>"));
  assert(file2md::LooksLikeWebChallenge(
      "<html><script>document.cookie='__jsl_clearance=token'</script></html>"));
  assert(file2md::LooksLikeWebChallenge(
      "<html><body>Please complete the Security Verification before "
      "continuing.</body></html>"));
  assert(file2md::LooksLikeWebChallenge(
      "<html><head><title>403 "
      "Forbidden</title></head><body>WAF</body></html>"));
  assert(!file2md::LooksLikeWebChallenge(
      "<html><body><article id='content'>normal "
      "article</article></body></html>"));
  return 0;
}
