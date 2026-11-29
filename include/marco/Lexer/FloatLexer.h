#ifndef MARCO_LEXER_FLOATLEXER_H
#define MARCO_LEXER_FLOATLEXER_H

#include "marco/Lexer/IntegerLexer.h"
#include "llvm/ADT/StringRef.h"
#include <limits>
#include <string>

namespace marco::lexer {
/// Used to build floats in the form upper.lower * (base ^ exponent) as
/// described by the Modelica specification.
template <unsigned int Base>
class FloatLexer {
  static_assert(Base == 10, "Only decimal numbers are supported");

public:
  /// Concatenate the number to the integer part.
  void addUpper(int i) {
    upperPart += i;
    upperDigits += static_cast<char>('0' + i);
  }

  /// Concatenate the number to the rational part.
  void addLower(int i) { lowerDigits += static_cast<char>('0' + i); }

  /// Concatenate the number to the exponent part.
  void addExponential(int i) {
    hasExponential = true;
    exponentialDigits += static_cast<char>('0' + i);
  }

  /// Set the exponent sign to + if true, - if false.
  void setSign(bool sign) {
    hasExponential = true;
    expSign = sign;
  }

  /// Return the X part to make it compatible with the IntegerLexer.
  int64_t getUpperPart() const { return upperPart.get(); }

  /// Return whether the X part is too large to be an integer. This is not a
  /// problem for floats, which are built from the digits.
  bool hasUpperPartOverflowed() const { return upperPart.hasOverflowed(); }

  /// Returns upper.lower * (base ^ (sign * exponent)).
  double get() const {
    // The digits are converted all at once, as they may not fit an integer.
    std::string number = "0" + upperDigits + "." + lowerDigits + "0";

    if (hasExponential) {
      number += expSign ? "e+0" : "e-0";
      number += exponentialDigits;
    }

    double result = 0;

    // The conversion fails only if the number can't be represented.
    if (llvm::StringRef(number).getAsDouble(result)) {
      return std::numeric_limits<double>::infinity();
    }

    return result;
  }

  void reset() {
    upperPart.reset();
    upperDigits.clear();
    lowerDigits.clear();
    hasExponential = false;
    exponentialDigits.clear();
    expSign = true;
  }

private:
  IntegerLexer<Base> upperPart;
  std::string upperDigits;
  std::string lowerDigits;
  bool hasExponential = false;
  std::string exponentialDigits;
  bool expSign = true;
};
} // namespace marco::lexer

#endif // MARCO_LEXER_FLOATLEXER_H
