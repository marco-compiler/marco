#include "marco/Modeling/AccessFunctionAffineConstant.h"
#include "marco/Modeling/AccessFunctionConstant.h"
#include "marco/Modeling/AccessFunctionEmpty.h"
#include "marco/Modeling/AccessFunctionGeneric.h"
#include "marco/Modeling/DimensionAccessAdd.h"
#include "marco/Modeling/DimensionAccessConstant.h"
#include "marco/Modeling/DimensionAccessDimension.h"
#include "marco/Modeling/DimensionAccessIndices.h"
#include "marco/Modeling/DimensionAccessRange.h"
#include "mlir/IR/MLIRContext.h"
#include "gtest/gtest.h"

#include "Common.h"

using namespace ::marco::modeling;
using namespace ::marco::test;

TEST(AccessFunction, mapPoint_constantAccess) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(mlir::getAffineConstantExpr(5, &ctx));

  auto affineMap = mlir::AffineMap::get(0, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  Point p({2, -5, 7});
  IndexSet mapped = accessFunction->map(p);
  EXPECT_EQ(mapped, Point(5));
}

TEST(AccessFunction, mapPoint_offsetAccess) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(getDimWithOffset(2, 3, &ctx));
  expressions.push_back(getDimWithOffset(0, -2, &ctx));

  auto affineMap = mlir::AffineMap::get(3, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  Point p({3, 7, -5});
  IndexSet mapped = accessFunction->map(p);
  EXPECT_EQ(mapped, Point({-2, 1}));
}

TEST(AccessFunction, isIdentity_empty) {
  mlir::MLIRContext ctx;

  auto affineMap = mlir::AffineMap::get(0, 0, {}, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_TRUE(accessFunction->isIdentity());
}

TEST(AccessFunction, isIdentity_emptyDimensions) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(mlir::getAffineConstantExpr(0, &ctx));

  auto affineMap = mlir::AffineMap::get(0, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_FALSE(accessFunction->isIdentity());
}

TEST(AccessFunction, isIdentity_emptyResults) {
  mlir::MLIRContext ctx;

  auto affineMap = mlir::AffineMap::get(1, 0, {}, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_FALSE(accessFunction->isIdentity());
}

TEST(AccessFunction, isIdentity_1d) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(mlir::getAffineDimExpr(0, &ctx));

  auto affineMap = mlir::AffineMap::get(1, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_TRUE(accessFunction->isIdentity());
}

TEST(AccessFunction, isIdentity_2d) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(mlir::getAffineDimExpr(0, &ctx));
  expressions.push_back(mlir::getAffineDimExpr(1, &ctx));

  auto affineMap = mlir::AffineMap::get(2, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_TRUE(accessFunction->isIdentity());
}

TEST(AccessFunction, isIdentity_3d) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions;
  expressions.push_back(mlir::getAffineDimExpr(0, &ctx));
  expressions.push_back(mlir::getAffineDimExpr(1, &ctx));
  expressions.push_back(mlir::getAffineDimExpr(2, &ctx));

  auto affineMap = mlir::AffineMap::get(3, 0, expressions, &ctx);
  auto accessFunction = std::make_unique<AccessFunctionGeneric>(affineMap);

  EXPECT_TRUE(accessFunction->isIdentity());
}

TEST(AccessFunction, combine) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<mlir::AffineExpr> expressions1;
  expressions1.push_back(getDimWithOffset(0, 3, &ctx));
  expressions1.push_back(getDimWithOffset(1, -2, &ctx));

  llvm::SmallVector<mlir::AffineExpr> expressions2;
  expressions2.push_back(getDimWithOffset(1, -1, &ctx));
  expressions2.push_back(getDimWithOffset(0, 4, &ctx));

  auto affineMap1 = mlir::AffineMap::get(2, 0, expressions1, &ctx);
  auto affineMap2 = mlir::AffineMap::get(2, 0, expressions2, &ctx);

  auto accessFunction1 = std::make_unique<AccessFunctionGeneric>(affineMap1);
  auto accessFunction2 = std::make_unique<AccessFunctionGeneric>(affineMap2);

  auto combinedAccessFunction = accessFunction1->combine(*accessFunction2);
  ASSERT_TRUE(combinedAccessFunction);

  Point p({5, 9});
  IndexSet mapped = combinedAccessFunction->map(p);
  EXPECT_EQ(mapped, IndexSet(Point({6, 12})));
}

TEST(AccessFunction, mapIndices_constantExpressionWithoutInductions) {
  mlir::MLIRContext ctx;

  auto space = std::make_shared<IndexSet>(MultidimensionalRange(Range(1, 4)));

  llvm::SmallVector<std::unique_ptr<DimensionAccess>> results;

  results.push_back(std::make_unique<DimensionAccessAdd>(
      &ctx,
      std::make_unique<DimensionAccessIndices>(&ctx, space, 0,
                                               llvm::SetVector<uint64_t>()),
      std::make_unique<DimensionAccessConstant>(&ctx, -1)));

  auto accessFunction = AccessFunction::build(&ctx, 0, results);

  EXPECT_EQ(accessFunction->map(IndexSet()),
            IndexSet(MultidimensionalRange(Range(0, 3))));
}

TEST(AccessFunction, mapIndices_dependentIterationSpaceDimensions) {
  mlir::MLIRContext ctx;

  auto space = std::make_shared<IndexSet>(
      MultidimensionalRange({Range(0, 3), Range(0, 2)}));

  llvm::SmallVector<uint64_t> firstDependencies;
  firstDependencies.push_back(1);

  llvm::SmallVector<uint64_t> secondDependencies;
  secondDependencies.push_back(0);

  llvm::SmallVector<std::unique_ptr<DimensionAccess>> results;

  results.push_back(std::make_unique<DimensionAccessIndices>(
      &ctx, space, 0,
      llvm::SetVector<uint64_t>(firstDependencies.begin(),
                                firstDependencies.end())));

  results.push_back(std::make_unique<DimensionAccessIndices>(
      &ctx, space, 1,
      llvm::SetVector<uint64_t>(secondDependencies.begin(),
                                secondDependencies.end())));

  auto accessFunction = AccessFunction::build(&ctx, 0, results);
  IndexSet mapped = accessFunction->map(IndexSet());

  EXPECT_EQ(mapped.rank(), 2);
  EXPECT_EQ(mapped, *space);
}

TEST(AccessFunction, mapIndices_emptyDependentIterationSpace) {
  mlir::MLIRContext ctx;

  auto space = std::make_shared<IndexSet>(
      MultidimensionalRange({Range(0, 3), Range(0, 2)}));

  *space -= MultidimensionalRange({Range(0, 3), Range(0, 2)});
  ASSERT_TRUE(space->empty());

  llvm::SmallVector<uint64_t> dependencies;
  dependencies.push_back(1);

  llvm::SmallVector<std::unique_ptr<DimensionAccess>> results;

  results.push_back(std::make_unique<DimensionAccessIndices>(
      &ctx, space, 0,
      llvm::SetVector<uint64_t>(dependencies.begin(), dependencies.end())));

  auto accessFunction = AccessFunction::build(&ctx, 0, results);

  // The iteration space has no points, and thus no index is accessed.
  EXPECT_TRUE(accessFunction->map(IndexSet()).empty());
}

TEST(AccessFunction, inverseMap_affineConstantWithLargerAccessedIndices) {
  mlir::MLIRContext ctx;

  auto affineMap =
      mlir::AffineMap::get(1, 0, mlir::getAffineConstantExpr(3, &ctx));

  auto accessFunction = AccessFunction::build(affineMap);
  ASSERT_TRUE(accessFunction->isa<AccessFunctionAffineConstant>());

  IndexSet parentIndices(MultidimensionalRange(Range(0, 5)));

  EXPECT_EQ(accessFunction->inverseMap(
                IndexSet(MultidimensionalRange(Range(3, 4))), parentIndices),
            parentIndices);

  EXPECT_EQ(accessFunction->inverseMap(
                IndexSet(MultidimensionalRange(Range(2, 5))), parentIndices),
            parentIndices);

  EXPECT_TRUE(accessFunction
                  ->inverseMap(IndexSet(MultidimensionalRange(Range(4, 6))),
                               parentIndices)
                  .empty());
}

TEST(AccessFunction, inverseMap_constantWithLargerAccessedIndices) {
  mlir::MLIRContext ctx;

  llvm::SmallVector<std::unique_ptr<DimensionAccess>> results;
  results.push_back(std::make_unique<DimensionAccessRange>(&ctx, Range(2, 4)));

  auto accessFunction = AccessFunction::build(&ctx, 1, results);
  ASSERT_TRUE(accessFunction->isa<AccessFunctionConstant>());

  IndexSet parentIndices(MultidimensionalRange(Range(0, 5)));

  EXPECT_EQ(accessFunction->inverseMap(
                IndexSet(MultidimensionalRange(Range(2, 4))), parentIndices),
            parentIndices);

  EXPECT_EQ(accessFunction->inverseMap(
                IndexSet(MultidimensionalRange(Range(0, 10))), parentIndices),
            parentIndices);

  EXPECT_TRUE(accessFunction
                  ->inverseMap(IndexSet(MultidimensionalRange(Range(5, 6))),
                               parentIndices)
                  .empty());

  EXPECT_TRUE(accessFunction
                  ->inverseMap(IndexSet(MultidimensionalRange(Range(2, 3))),
                               parentIndices)
                  .empty());
}

TEST(AccessFunction, inverseMap_empty) {
  mlir::MLIRContext ctx;

  auto accessFunction =
      AccessFunction::build(mlir::AffineMap::get(0, 0, {}, &ctx));
  ASSERT_TRUE(accessFunction->isa<AccessFunctionEmpty>());

  IndexSet emptySet;
  IndexSet scalarSet(Point(llvm::ArrayRef<Point::data_type>{}));

  auto reference = [&](const IndexSet &accessedIndices,
                       const IndexSet &parentIndices) {
    llvm::SmallVector<Point> result;

    for (const Point &point : parentIndices) {
      if (accessedIndices.contains(accessFunction->map(point))) {
        result.push_back(point);
      }
    }

    return IndexSet(result);
  };

  EXPECT_EQ(accessFunction->inverseMap(emptySet, emptySet),
            reference(emptySet, emptySet));

  EXPECT_EQ(accessFunction->inverseMap(scalarSet, emptySet),
            reference(scalarSet, emptySet));
}

// [i0 - 1] and [i0 - 2].
TEST(AccessFunction, isKnownDisjoint_constantOffset) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);

  auto lhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0 - 1));
  auto rhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0 - 2));

  EXPECT_TRUE(lhs->isKnownDisjoint(*rhs));
  EXPECT_TRUE(rhs->isKnownDisjoint(*lhs));
}

// [i0][0] and [i0][1].
TEST(AccessFunction, isKnownDisjoint_constantOffsetInOneResult) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);
  mlir::AffineExpr zero = mlir::getAffineConstantExpr(0, &ctx);
  mlir::AffineExpr one = mlir::getAffineConstantExpr(1, &ctx);

  auto lhs =
      AccessFunction::build(mlir::AffineMap::get(1, 0, {d0, zero}, &ctx));

  auto rhs = AccessFunction::build(mlir::AffineMap::get(1, 0, {d0, one}, &ctx));

  EXPECT_TRUE(lhs->isKnownDisjoint(*rhs));
}

// [i0] and [i0].
TEST(AccessFunction, isKnownDisjoint_sameAccess) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);

  auto lhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0));
  auto rhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0));

  EXPECT_FALSE(lhs->isKnownDisjoint(*rhs));
}

// [i0] and [2 * i0], both accessing 0 for i0 = 0.
TEST(AccessFunction, isKnownDisjoint_differentCoefficients) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);

  auto lhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0));
  auto rhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0 * 2));

  EXPECT_FALSE(lhs->isKnownDisjoint(*rhs));
}

// [i0] and [3], both accessing 3 for i0 = 3.
TEST(AccessFunction, isKnownDisjoint_constantAccess) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);
  mlir::AffineExpr three = mlir::getAffineConstantExpr(3, &ctx);

  auto lhs = AccessFunction::build(mlir::AffineMap::get(1, 0, d0));
  auto rhs = AccessFunction::build(mlir::AffineMap::get(1, 0, three));

  EXPECT_FALSE(lhs->isKnownDisjoint(*rhs));
}

// [i0][0:2] and [i0][3], which are disjoint but not detected as such.
TEST(AccessFunction, isKnownDisjoint_rangeAccess) {
  mlir::MLIRContext ctx;
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &ctx);
  mlir::AffineExpr three = mlir::getAffineConstantExpr(3, &ctx);

  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> rangeResults;
  rangeResults.push_back(std::make_unique<DimensionAccessDimension>(&ctx, 0));
  rangeResults.push_back(
      std::make_unique<DimensionAccessRange>(&ctx, Range(0, 2)));

  auto lhs = AccessFunction::build(&ctx, 1, rangeResults);

  auto rhs =
      AccessFunction::build(mlir::AffineMap::get(1, 0, {d0, three}, &ctx));

  EXPECT_FALSE(lhs->isKnownDisjoint(*rhs));
  EXPECT_FALSE(rhs->isKnownDisjoint(*lhs));
}
