#include "marco/Modeling/MCIMGroup.h"
#include "marco/Modeling/DimensionAccessDimension.h"
#include "marco/Modeling/DimensionAccessRange.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/MLIRContext.h"
#include "gtest/gtest.h"

using namespace ::marco::modeling;

namespace {
// x[i][0:2]
std::unique_ptr<AccessFunction> buildRangeAccess(mlir::MLIRContext &context) {
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> results;
  results.push_back(std::make_unique<DimensionAccessDimension>(&context, 0));
  results.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 2)));

  return AccessFunction::build(&context, 1, results);
}
} // namespace

// Removing the values accessed by another access function removes the keys
// accessing some of them, and returns the other values of those keys.
TEST(MCIMGroup, removeKeysWithAccessedValues_partialValues) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  // x[i][1]
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);
  mlir::AffineExpr one = mlir::getAffineConstantExpr(1, &context);
  auto removedAccess =
      AccessFunction::build(mlir::AffineMap::get(1, 0, {d0, one}, &context));

  IndexSet keptPoints = group->removeKeysWithAccessedValues(
      IndexSet(MultidimensionalRange(Range(0, 2))), *removedAccess);

  EXPECT_EQ(group->getKeys(), IndexSet(Point(2)));

  IndexSet expectedPoints;
  expectedPoints += Point({0, 0, 0});
  expectedPoints += Point({1, 1, 0});

  EXPECT_EQ(keptPoints, expectedPoints);
}

// The keys whose values are accessed by the other access function only for
// other keys are kept.
TEST(MCIMGroup, removeKeysWithAccessedValues_otherKeys) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  // x[i + 1][0]
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);
  mlir::AffineExpr zero = mlir::getAffineConstantExpr(0, &context);
  auto removedAccess = AccessFunction::build(
      mlir::AffineMap::get(1, 0, {d0 + 1, zero}, &context));

  IndexSet keptPoints = group->removeKeysWithAccessedValues(
      IndexSet(MultidimensionalRange(Range(0, 3))), *removedAccess);

  EXPECT_EQ(group->getKeys(), IndexSet(MultidimensionalRange(Range(0, 3))));
  EXPECT_TRUE(keptPoints.empty());
}

// Removing the values accessed by the same access function removes the keys.
TEST(MCIMGroup, removeKeysWithAccessedValues_sameAccess) {
  mlir::MLIRContext context;
  auto access = buildRangeAccess(context);
  auto group = MCIMGroup::build(*access);
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  IndexSet keptPoints =
      group->removeKeysWithAccessedValues(IndexSet(Point(1)), *access);

  IndexSet expectedKeys;
  expectedKeys += Point(0);
  expectedKeys += Point(2);

  EXPECT_EQ(group->getKeys(), expectedKeys);
  EXPECT_TRUE(keptPoints.empty());
}

// [i] and [2 * i] access the same index only for i = 0.
TEST(MCIMGroup, removeKeysWithAccessedValues_affineAccesses) {
  mlir::MLIRContext context;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);

  auto group =
      MCIMGroup::build(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0)));

  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 4))));

  IndexSet keptPoints = group->removeKeysWithAccessedValues(
      IndexSet(MultidimensionalRange(Range(0, 4))),
      *AccessFunction::build(mlir::AffineMap::get(1, 0, d0 * 2)));

  EXPECT_EQ(group->getKeys(), IndexSet(MultidimensionalRange(Range(1, 4))));
  EXPECT_TRUE(keptPoints.empty());
}

// Only the keys belonging to the group are removed.
TEST(MCIMGroup, removeKeysWithValues_keysNotInGroup) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(Point(0)));

  IndexSet keptPoints =
      group->removeKeysWithValues(IndexSet(Point(1)), IndexSet(Point({0, 0})));

  EXPECT_EQ(group->getKeys(), IndexSet(Point(0)));
  EXPECT_TRUE(keptPoints.empty());
}

// The keys of an affine access mapping to the removed values are removed,
// without other values to keep.
TEST(MCIMGroup, removeKeysWithValues_affineAccess) {
  mlir::MLIRContext context;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);

  // x[i + 1]
  auto group = MCIMGroup::build(
      *AccessFunction::build(mlir::AffineMap::get(1, 0, d0 + 1)));

  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 5))));

  IndexSet keptPoints =
      group->removeKeysWithValues(IndexSet(MultidimensionalRange(Range(0, 3))),
                                  IndexSet(MultidimensionalRange(Range(2, 5))));

  IndexSet expectedKeys;
  expectedKeys += Point(0);
  expectedKeys += MultidimensionalRange(Range(3, 5));

  EXPECT_EQ(group->getKeys(), expectedKeys);
  EXPECT_TRUE(keptPoints.empty());
}

// Unsetting a value of a range access removes the key and returns its other
// values.
TEST(MCIMGroup, unset_rangeAccess) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  IndexSet keptPoints = group->unset(Point(1), Point({1, 1}));

  IndexSet expectedKeys;
  expectedKeys += Point(0);
  expectedKeys += Point(2);

  EXPECT_EQ(group->getKeys(), expectedKeys);
  EXPECT_EQ(keptPoints, IndexSet(Point({1, 1, 0})));
}

// Unsetting a value not accessed by the key keeps the key.
TEST(MCIMGroup, unset_valueNotAccessed) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  IndexSet keptPoints = group->unset(Point(1), Point({0, 0}));

  EXPECT_EQ(group->getKeys(), IndexSet(MultidimensionalRange(Range(0, 3))));
  EXPECT_TRUE(keptPoints.empty());
}

// x[1]
TEST(MCIMGroup, unset_affineConstantAccess) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineConstantExpr(1, &context))));

  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  EXPECT_TRUE(group->unset(Point(1), Point(2)).empty());
  EXPECT_EQ(group->getKeys(), IndexSet(MultidimensionalRange(Range(0, 3))));

  EXPECT_TRUE(group->unset(Point(1), Point(1)).empty());

  IndexSet expectedKeys;
  expectedKeys += Point(0);
  expectedKeys += Point(2);

  EXPECT_EQ(group->getKeys(), expectedKeys);
}

// Removing values accessed by some of the keys removes them and returns their
// other values.
TEST(MCIMGroup, removeValues_rangeAccess) {
  mlir::MLIRContext context;
  auto group = MCIMGroup::build(*buildRangeAccess(context));
  group->addKeys(IndexSet(MultidimensionalRange(Range(0, 3))));

  IndexSet removedValues;
  removedValues += Point({0, 1});
  removedValues += Point({2, 0});

  IndexSet keptPoints = group->removeValues(removedValues);

  IndexSet expectedPoints;
  expectedPoints += Point({0, 0, 0});
  expectedPoints += Point({2, 2, 1});

  EXPECT_EQ(group->getKeys(), IndexSet(Point(1)));
  EXPECT_EQ(keptPoints, expectedPoints);
}

// The values kept for a removed key may form multiple ranges.
TEST(MCIMGroup, removeKeysWithValues_keptRanges) {
  mlir::MLIRContext context;

  // x[i][0:5]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> results;
  results.push_back(std::make_unique<DimensionAccessDimension>(&context, 0));
  results.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 5)));

  auto group = MCIMGroup::build(*AccessFunction::build(&context, 1, results));
  group->addKeys(IndexSet(Point(1)));

  IndexSet keptPoints = group->unset(Point(1), Point({1, 2}));

  IndexSet expectedPoints;
  expectedPoints +=
      MultidimensionalRange({Range(1, 2), Range(1, 2), Range(0, 2)});
  expectedPoints +=
      MultidimensionalRange({Range(1, 2), Range(1, 2), Range(3, 5)});

  EXPECT_TRUE(group->empty());
  EXPECT_EQ(keptPoints, expectedPoints);
}
