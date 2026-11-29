#include "marco/Lexer/IntegerLexer.h"
#include "gtest/gtest.h"

using namespace ::marco::lexer;

TEST(IntegerLexer, defaultShouldBeZero) {
  IntegerLexer<10> lex;
  EXPECT_EQ(lex.get(), 0);
}

TEST(IntegerLexer, insertionShouldWork) {
  IntegerLexer<10> lex;

  lex += 9;
  EXPECT_EQ(lex.get(), 9);

  lex += 7;
  EXPECT_EQ(lex.get(), 97);
}

TEST(IntegerLexer, overflowShouldBeDetected) {
  IntegerLexer<10> lex;

  for (char c : std::string("9223372036854775807")) {
    lex += c - '0';
  }

  EXPECT_FALSE(lex.hasOverflowed());
  EXPECT_EQ(lex.get(), INT64_MAX);

  lex.reset();

  for (char c : std::string("9223372036854775808")) {
    lex += c - '0';
  }

  EXPECT_TRUE(lex.hasOverflowed());

  lex.reset();
  EXPECT_FALSE(lex.hasOverflowed());
}
