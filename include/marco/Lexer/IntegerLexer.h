#ifndef MARCO_LEXER_INTEGERLEXER_H
#define MARCO_LEXER_INTEGERLEXER_H

#include <cstdint>
#include <limits>

namespace marco::lexer {
/// An integer lexer is a object that can be feed with
/// integers a1, a2 ... aN and will build the integer
/// (a1*base^N) + (a2*base^N-1) ... + (aN*base^1);
///
/// It is used to parse unsigned integers.
template <unsigned int Base = 10>
class IntegerLexer {
public:
  /// Creates a new IntegerLexer loaded with the provided int.
  IntegerLexer(int64_t value = 0) : value(value) {}

  /// Adds the next element to the integer.
  IntegerLexer operator+=(int i) {
    constexpr int64_t max = std::numeric_limits<int64_t>::max();

    if (overflowed || value > (max - i) / static_cast<int64_t>(Base)) {
      overflowed = true;
      value = max;
    } else {
      value = value * Base + i;
    }

    return *this;
  }

  /// Returns the currently built value, which is saturated in case of overflow.
  int64_t get() const { return value; }

  /// Returns whether the integer is too large to be represented.
  bool hasOverflowed() const { return overflowed; }

  void reset() {
    value = 0;
    overflowed = false;
  }

private:
  int64_t value;
  bool overflowed = false;
};
} // namespace marco::lexer

#endif // MARCO_LEXER_INTEGERLEXER_H
