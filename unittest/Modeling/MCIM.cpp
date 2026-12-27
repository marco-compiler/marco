#include "marco/Modeling/MCIM.h"
#include "marco/Modeling/AccessFunctionConstant.h"
#include "marco/Modeling/DimensionAccessDimension.h"
#include "marco/Modeling/DimensionAccessRange.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace ::marco::modeling;
using namespace ::marco::modeling::internal;

//===----------------------------------------------------------------------===//
// Equally dimensioned equations and variables
//===----------------------------------------------------------------------===//

TEST(MCIM_SameRank, indexesIterator) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 3)});

  MCIM mcim(eq, var);

  std::vector<std::pair<Point, Point>> actual;

  for (auto [equation, variable] :
       llvm::make_range(mcim.indicesBegin(), mcim.indicesEnd())) {
    actual.emplace_back(equation, variable);
  }

  std::vector<std::pair<Point, Point>> expected;

  for (auto equation : eq) {
    for (auto variable : var) {
      expected.push_back(std::make_pair(equation, variable));
    }
  }

  ASSERT_THAT(actual, testing::UnorderedElementsAreArray(expected.begin(),
                                                         expected.end()));
}

//===----------------------------------------------------------------------===//
// Equally dimensioned equations and variables, but ragged
//===----------------------------------------------------------------------===//

TEST(MCIM_SameRank, indexesIteratorRagged) {
  // IndexSet representing the indexes of an array of shape [2,{2,3}]
  IndexSet eq({
      MultidimensionalRange({Range(0, 3), Range(0, 3)}),
      MultidimensionalRange({Range(0, 3), Range(0, 4)}),
  });

  MultidimensionalRange var({Range(0, 2), Range(0, 3)});

  MCIM mcim(eq, IndexSet(var));

  std::vector<std::pair<Point, Point>> actual;

  for (auto [equation, variable] :
       llvm::make_range(mcim.indicesBegin(), mcim.indicesEnd())) {
    actual.emplace_back(equation, variable);
  }

  std::vector<std::pair<Point, Point>> expected;

  for (auto equation : eq) {
    for (auto variable : var) {
      expected.push_back(std::make_pair(equation, variable));
    }
  }

  ASSERT_THAT(actual, testing::UnorderedElementsAreArray(expected.begin(),
                                                         expected.end()));
}

// Try setting to true the 4 vertices of the matrix.
//
//       (0,0)  (0,1)  (1,0)  (1,1)  (2,0)  (2,1)  (3,0)  (3,1)
// (4,2)   1      0      0      0      0      0      0      1
// (4,3)   0      0      0      0      0      0      0      0
// (5,2)   0      0      0      0      0      0      0      0
// (5,3)   1      0      0      0      0      0      0      1

TEST(MCIM_SameRank, set) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 4), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set({4, 2}, {0, 0});
  mcim.set({4, 2}, {3, 1});
  mcim.set({5, 3}, {0, 0});
  mcim.set({5, 3}, {3, 1});

  EXPECT_TRUE(mcim.get({4, 2}, {0, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {0, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {1, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {1, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {2, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {2, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {3, 0}));
  EXPECT_TRUE(mcim.get({4, 2}, {3, 1}));

  EXPECT_FALSE(mcim.get({4, 3}, {0, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {0, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {1, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {1, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {2, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {2, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {3, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {3, 1}));

  EXPECT_FALSE(mcim.get({5, 2}, {0, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {0, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {1, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {1, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {2, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {2, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {3, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {3, 1}));

  EXPECT_TRUE(mcim.get({5, 3}, {0, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {0, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {1, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {1, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {2, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {2, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {3, 0}));
  EXPECT_TRUE(mcim.get({5, 3}, {3, 1}));
}

// Try setting to true the 4 vertices of the matrix.
//
//       (0,0)  (0,1)  (1,0)  (1,1)  (2,0)  (2,1)  (3,0)  (3,1)
// (4,2)   1      0      0      0      0      0      0      1
// (4,3)   0      0      0      0      0      0      0      0
// (5,2)   0      0      0      0      0      0      0      0
// (5,3)   1      0      0      0      0      0      0      1
// (5,4)   0      0      0      0      0      0      0      1
TEST(MCIM_SameRank, setRagged) {

  IndexSet eq({
      MultidimensionalRange({Range(4, 6), Range(2, 4)}),
      MultidimensionalRange({Range(5, 6), Range(4, 5)}),
  });

  MultidimensionalRange var({Range(0, 4), Range(0, 2)});

  MCIM mcim(eq, IndexSet(var));
  mcim.set({4, 2}, {0, 0});
  mcim.set({4, 2}, {3, 1});
  mcim.set({5, 3}, {0, 0});
  mcim.set({5, 3}, {3, 1});
  mcim.set({5, 4}, {2, 1});

  EXPECT_TRUE(mcim.get({4, 2}, {0, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {0, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {1, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {1, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {2, 0}));
  EXPECT_FALSE(mcim.get({4, 2}, {2, 1}));
  EXPECT_FALSE(mcim.get({4, 2}, {3, 0}));
  EXPECT_TRUE(mcim.get({4, 2}, {3, 1}));

  EXPECT_FALSE(mcim.get({4, 3}, {0, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {0, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {1, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {1, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {2, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {2, 1}));
  EXPECT_FALSE(mcim.get({4, 3}, {3, 0}));
  EXPECT_FALSE(mcim.get({4, 3}, {3, 1}));

  EXPECT_FALSE(mcim.get({5, 2}, {0, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {0, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {1, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {1, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {2, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {2, 1}));
  EXPECT_FALSE(mcim.get({5, 2}, {3, 0}));
  EXPECT_FALSE(mcim.get({5, 2}, {3, 1}));

  EXPECT_TRUE(mcim.get({5, 3}, {0, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {0, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {1, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {1, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {2, 0}));
  EXPECT_FALSE(mcim.get({5, 3}, {2, 1}));
  EXPECT_FALSE(mcim.get({5, 3}, {3, 0}));
  EXPECT_TRUE(mcim.get({5, 3}, {3, 1}));

  EXPECT_FALSE(mcim.get({5, 4}, {0, 0}));
  EXPECT_FALSE(mcim.get({5, 4}, {0, 1}));
  EXPECT_FALSE(mcim.get({5, 4}, {1, 0}));
  EXPECT_FALSE(mcim.get({5, 4}, {1, 1}));
  EXPECT_FALSE(mcim.get({5, 4}, {2, 0}));
  EXPECT_TRUE(mcim.get({5, 4}, {2, 1}));
  EXPECT_FALSE(mcim.get({5, 4}, {3, 0}));
  EXPECT_FALSE(mcim.get({5, 4}, {3, 1}));
}

// Sum of MCIMs.
//
// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      1      0
// (4,3)   1      0      1      0
// (5,2)   0      1      0      1
// (5,3)   1      0      0      1
//
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   1      0      0      1
// (4,3)   1      0      0      1
// (5,2)   0      1      1      0
// (5,3)   0      1      1      0
//
// Expected result:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   1      1      1      1
// (4,3)   1      0      1      1
// (5,2)   0      1      1      1
// (5,3)   1      1      1      1

TEST(MCIM_SameRank, sum) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim1(eq, var);
  mcim1.set({4, 2}, {0, 1});
  mcim1.set({4, 2}, {1, 0});
  mcim1.set({4, 3}, {0, 0});
  mcim1.set({4, 3}, {1, 0});
  mcim1.set({5, 2}, {0, 1});
  mcim1.set({5, 2}, {1, 1});
  mcim1.set({5, 3}, {0, 0});
  mcim1.set({5, 3}, {1, 1});

  MCIM mcim2(eq, var);
  mcim2.set({4, 2}, {0, 0});
  mcim2.set({4, 2}, {1, 1});
  mcim2.set({4, 3}, {0, 0});
  mcim2.set({4, 3}, {1, 1});
  mcim2.set({5, 2}, {0, 1});
  mcim2.set({5, 2}, {1, 0});
  mcim2.set({5, 3}, {0, 1});
  mcim2.set({5, 3}, {1, 0});

  MCIM result = mcim1 + mcim2;

  EXPECT_TRUE(result.get({4, 2}, {0, 0}));
  EXPECT_TRUE(result.get({4, 2}, {0, 1}));
  EXPECT_TRUE(result.get({4, 2}, {1, 0}));
  EXPECT_TRUE(result.get({4, 2}, {1, 1}));
  EXPECT_TRUE(result.get({4, 3}, {0, 0}));
  EXPECT_FALSE(result.get({4, 3}, {0, 1}));
  EXPECT_TRUE(result.get({4, 3}, {1, 0}));
  EXPECT_TRUE(result.get({4, 3}, {1, 1}));
  EXPECT_FALSE(result.get({5, 2}, {0, 0}));
  EXPECT_TRUE(result.get({5, 2}, {0, 1}));
  EXPECT_TRUE(result.get({5, 2}, {1, 0}));
  EXPECT_TRUE(result.get({5, 2}, {1, 1}));
  EXPECT_TRUE(result.get({5, 3}, {0, 0}));
  EXPECT_TRUE(result.get({5, 3}, {0, 1}));
  EXPECT_TRUE(result.get({5, 3}, {1, 0}));
  EXPECT_TRUE(result.get({5, 3}, {1, 1}));
}

// Difference of MCIMs.
//
// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      1      0
// (4,3)   1      0      1      0
// (5,2)   0      1      0      1
// (5,3)   1      0      0      1
//
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   1      0      0      1
// (4,3)   1      0      0      1
// (5,2)   0      1      1      0
// (5,3)   0      1      1      0
//
// Expected result:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      1      0
// (4,3)   0      0      1      0
// (5,2)   0      0      0      1
// (5,3)   1      0      0      1

TEST(MCIM_SameRank, difference) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim1(eq, var);
  mcim1.set({4, 2}, {0, 1});
  mcim1.set({4, 2}, {1, 0});
  mcim1.set({4, 3}, {0, 0});
  mcim1.set({4, 3}, {1, 0});
  mcim1.set({5, 2}, {0, 1});
  mcim1.set({5, 2}, {1, 1});
  mcim1.set({5, 3}, {0, 0});
  mcim1.set({5, 3}, {1, 1});

  MCIM mcim2(eq, var);
  mcim2.set({4, 2}, {0, 0});
  mcim2.set({4, 2}, {1, 1});
  mcim2.set({4, 3}, {0, 0});
  mcim2.set({4, 3}, {1, 1});
  mcim2.set({5, 2}, {0, 1});
  mcim2.set({5, 2}, {1, 0});
  mcim2.set({5, 3}, {0, 1});
  mcim2.set({5, 3}, {1, 0});

  MCIM result = mcim1 - mcim2;

  EXPECT_FALSE(result.get({4, 2}, {0, 0}));
  EXPECT_TRUE(result.get({4, 2}, {0, 1}));
  EXPECT_TRUE(result.get({4, 2}, {1, 0}));
  EXPECT_FALSE(result.get({4, 2}, {1, 1}));
  EXPECT_FALSE(result.get({4, 3}, {0, 0}));
  EXPECT_FALSE(result.get({4, 3}, {0, 1}));
  EXPECT_TRUE(result.get({4, 3}, {1, 0}));
  EXPECT_FALSE(result.get({4, 3}, {1, 1}));
  EXPECT_FALSE(result.get({5, 2}, {0, 0}));
  EXPECT_FALSE(result.get({5, 2}, {0, 1}));
  EXPECT_FALSE(result.get({5, 2}, {1, 0}));
  EXPECT_TRUE(result.get({5, 2}, {1, 1}));
  EXPECT_TRUE(result.get({5, 3}, {0, 0}));
  EXPECT_FALSE(result.get({5, 3}, {0, 1}));
  EXPECT_FALSE(result.get({5, 3}, {1, 0}));
  EXPECT_TRUE(result.get({5, 3}, {1, 1}));
}

// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)  (2,0)  (2,1)  (3,0)  (3,1)  (4,0)  (4,1)
// (4,2)   0      1      0      0      0      0      1      1      1      1
// (4,3)   0      0      1      0      0      0      1      0      0      1
// (5,2)   0      0      0      1      0      0      0      1      0      1
// (5,3)   0      0      0      0      1      0      0      0      1      1
//
// Expected result:
// {(0,1), (1,0), (1,1), (2,0), (3,0), (3,1), (4,0), (4,1)}

TEST(MCIM_SameRank, flattenRows) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 5), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set({4, 2}, {0, 1});
  mcim.set({4, 2}, {3, 0});
  mcim.set({4, 2}, {3, 1});
  mcim.set({4, 2}, {4, 0});
  mcim.set({4, 2}, {4, 1});
  mcim.set({4, 3}, {1, 0});
  mcim.set({4, 3}, {3, 0});
  mcim.set({4, 3}, {4, 1});
  mcim.set({5, 2}, {1, 1});
  mcim.set({5, 2}, {3, 1});
  mcim.set({5, 2}, {4, 1});
  mcim.set({5, 3}, {2, 0});
  mcim.set({5, 3}, {4, 0});
  mcim.set({5, 3}, {4, 1});

  IndexSet flattened = mcim.flattenRows();

  EXPECT_FALSE(flattened.contains(Point({0, 0})));
  EXPECT_TRUE(flattened.contains(Point({0, 1})));
  EXPECT_TRUE(flattened.contains(Point({1, 0})));
  EXPECT_TRUE(flattened.contains(Point({1, 1})));
  EXPECT_TRUE(flattened.contains(Point({2, 0})));
  EXPECT_FALSE(flattened.contains(Point({2, 1})));
  EXPECT_TRUE(flattened.contains(Point({3, 0})));
  EXPECT_TRUE(flattened.contains(Point({3, 1})));
  EXPECT_TRUE(flattened.contains(Point({4, 0})));
  EXPECT_TRUE(flattened.contains(Point({4, 1})));
}

// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,1)   0      0      0      0
// (4,2)   1      0      0      0
// (4,3)   0      1      0      0
// (5,1)   0      0      1      0
// (5,2)   0      0      0      1
// (5,3)   1      1      0      0
// (6,1)   1      0      1      0
// (6,2)   1      0      0      1
// (6,3)   1      1      1      1
//
// Expected result:
// {(4,1), (4,2), (4,3), (5,1), (5,2), (5,3), (6,1), (6,2), (6,3)}

TEST(MCIM_SameRank, flattenColumns) {
  MultidimensionalRange eq({Range(4, 7), Range(1, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set({4, 2}, {0, 0});
  mcim.set({4, 3}, {0, 1});
  mcim.set({5, 1}, {1, 0});
  mcim.set({5, 2}, {1, 1});
  mcim.set({5, 3}, {0, 0});
  mcim.set({5, 3}, {0, 1});
  mcim.set({6, 1}, {0, 0});
  mcim.set({6, 1}, {1, 0});
  mcim.set({6, 2}, {0, 0});
  mcim.set({6, 2}, {1, 1});
  mcim.set({6, 3}, {0, 0});
  mcim.set({6, 3}, {0, 1});
  mcim.set({6, 3}, {1, 0});
  mcim.set({6, 3}, {1, 1});

  IndexSet flattened = mcim.flattenColumns();

  EXPECT_FALSE(flattened.contains(Point({4, 1})));
  EXPECT_TRUE(flattened.contains(Point({4, 2})));
  EXPECT_TRUE(flattened.contains(Point({4, 3})));
  EXPECT_TRUE(flattened.contains(Point({5, 1})));
  EXPECT_TRUE(flattened.contains(Point({5, 2})));
  EXPECT_TRUE(flattened.contains(Point({5, 3})));
  EXPECT_TRUE(flattened.contains(Point({6, 1})));
  EXPECT_TRUE(flattened.contains(Point({6, 2})));
  EXPECT_TRUE(flattened.contains(Point({6, 3})));
}

// Filter a MCIM by row.
//
// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      0      1
// (4,3)   1      0      1      0
// (5,2)   0      1      0      1
// (5,3)   1      0      1      0
//
// {(4,2), (5,3)}
//
// Expected result:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      0      1
// (4,3)   0      0      0      0
// (5,2)   0      0      0      0
// (5,3)   1      0      1      0

TEST(MCIM_SameRank, rowsFilter) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set({4, 2}, {0, 1});
  mcim.set({4, 2}, {1, 1});
  mcim.set({4, 3}, {0, 0});
  mcim.set({4, 3}, {1, 0});
  mcim.set({5, 2}, {0, 1});
  mcim.set({5, 2}, {1, 1});
  mcim.set({5, 3}, {0, 0});
  mcim.set({5, 3}, {1, 0});

  IndexSet filter;
  filter += Point({4, 2});
  filter += Point({5, 3});

  MCIM result = mcim.filterRows(filter);

  EXPECT_FALSE(result.get({4, 2}, {0, 0}));
  EXPECT_TRUE(result.get({4, 2}, {0, 1}));
  EXPECT_FALSE(result.get({4, 2}, {1, 0}));
  EXPECT_TRUE(result.get({4, 2}, {1, 1}));

  EXPECT_FALSE(result.get({4, 3}, {0, 0}));
  EXPECT_FALSE(result.get({4, 3}, {0, 1}));
  EXPECT_FALSE(result.get({4, 3}, {1, 0}));
  EXPECT_FALSE(result.get({4, 3}, {1, 1}));

  EXPECT_FALSE(result.get({5, 2}, {0, 0}));
  EXPECT_FALSE(result.get({5, 2}, {0, 1}));
  EXPECT_FALSE(result.get({5, 2}, {1, 0}));
  EXPECT_FALSE(result.get({5, 2}, {1, 1}));

  EXPECT_TRUE(result.get({5, 3}, {0, 0}));
  EXPECT_FALSE(result.get({5, 3}, {0, 1}));
  EXPECT_TRUE(result.get({5, 3}, {1, 0}));
  EXPECT_FALSE(result.get({5, 3}, {1, 1}));
}

// Filter a MCIM by column.
//
// Input:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      1      0      1
// (4,3)   1      0      1      0
// (5,2)   0      1      0      1
// (5,3)   1      0      1      0
//
// {(0,0), (1,1)}
//
// Expected result:
//       (0,0)  (0,1)  (1,0)  (1,1)
// (4,2)   0      0      0      1
// (4,3)   1      0      0      0
// (5,2)   0      0      0      1
// (5,3)   1      0      0      0

TEST(MCIM_SameRank, columnsFilter) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set({4, 2}, {0, 1});
  mcim.set({4, 2}, {1, 1});
  mcim.set({4, 3}, {0, 0});
  mcim.set({4, 3}, {1, 0});
  mcim.set({5, 2}, {0, 1});
  mcim.set({5, 2}, {1, 1});
  mcim.set({5, 3}, {0, 0});
  mcim.set({5, 3}, {1, 0});

  IndexSet filter;
  filter += Point({0, 0});
  filter += Point({1, 1});

  MCIM result = mcim.filterColumns(filter);

  EXPECT_FALSE(result.get({4, 2}, {0, 0}));
  EXPECT_FALSE(result.get({4, 2}, {0, 1}));
  EXPECT_FALSE(result.get({4, 2}, {1, 0}));
  EXPECT_TRUE(result.get({4, 2}, {1, 1}));

  EXPECT_TRUE(result.get({4, 3}, {0, 0}));
  EXPECT_FALSE(result.get({4, 3}, {0, 1}));
  EXPECT_FALSE(result.get({4, 3}, {1, 0}));
  EXPECT_FALSE(result.get({4, 3}, {1, 1}));

  EXPECT_FALSE(result.get({5, 2}, {0, 0}));
  EXPECT_FALSE(result.get({5, 2}, {0, 1}));
  EXPECT_FALSE(result.get({5, 2}, {1, 0}));
  EXPECT_TRUE(result.get({5, 2}, {1, 1}));

  EXPECT_TRUE(result.get({5, 3}, {0, 0}));
  EXPECT_FALSE(result.get({5, 3}, {0, 1}));
  EXPECT_FALSE(result.get({5, 3}, {1, 0}));
  EXPECT_FALSE(result.get({5, 3}, {1, 1}));
}

//===----------------------------------------------------------------------===//
// Underdimensioned variables
//===----------------------------------------------------------------------===//

TEST(MCIM_UnderdimensionedVariables, indexesIterator) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 6));

  MCIM mcim(eq, var);

  std::vector<std::pair<Point, Point>> actual;

  for (auto [equation, variable] :
       llvm::make_range(mcim.indicesBegin(), mcim.indicesEnd())) {
    actual.emplace_back(equation, variable);
  }

  std::vector<std::pair<Point, Point>> expected;

  for (auto equation : eq) {
    for (auto variable : var) {
      expected.push_back(std::make_pair(equation, variable));
    }
  }

  ASSERT_THAT(actual, testing::UnorderedElementsAreArray(expected.begin(),
                                                         expected.end()));
}

// Try setting to true the 4 vertices of the matrix.
//
//       (0)  (1)  (2)  (3)  (4)  (5)  (6)  (7)  (8)
// (4,2)  1    0    0    0    0    0    0    0    1
// (4,3)  0    0    0    0    0    0    0    0    0
// (5,2)  0    0    0    0    0    0    0    0    0
// (5,3)  1    0    0    0    0    0    0    0    1

TEST(MCIM_UnderdimensionedVariables, set) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 9));

  MCIM mcim(eq, var);
  mcim.set({4, 2}, 0);
  mcim.set({4, 2}, 8);
  mcim.set({5, 3}, 0);
  mcim.set({5, 3}, 8);

  EXPECT_TRUE(mcim.get({4, 2}, 0));
  EXPECT_FALSE(mcim.get({4, 2}, 1));
  EXPECT_FALSE(mcim.get({4, 2}, 2));
  EXPECT_FALSE(mcim.get({4, 2}, 3));
  EXPECT_FALSE(mcim.get({4, 2}, 4));
  EXPECT_FALSE(mcim.get({4, 2}, 5));
  EXPECT_FALSE(mcim.get({4, 2}, 6));
  EXPECT_FALSE(mcim.get({4, 2}, 7));
  EXPECT_TRUE(mcim.get({4, 2}, 8));

  EXPECT_FALSE(mcim.get({4, 3}, 0));
  EXPECT_FALSE(mcim.get({4, 3}, 1));
  EXPECT_FALSE(mcim.get({4, 3}, 2));
  EXPECT_FALSE(mcim.get({4, 3}, 3));
  EXPECT_FALSE(mcim.get({4, 3}, 4));
  EXPECT_FALSE(mcim.get({4, 3}, 5));
  EXPECT_FALSE(mcim.get({4, 3}, 6));
  EXPECT_FALSE(mcim.get({4, 3}, 7));
  EXPECT_FALSE(mcim.get({4, 3}, 8));

  EXPECT_FALSE(mcim.get({5, 2}, 0));
  EXPECT_FALSE(mcim.get({5, 2}, 1));
  EXPECT_FALSE(mcim.get({5, 2}, 2));
  EXPECT_FALSE(mcim.get({5, 2}, 3));
  EXPECT_FALSE(mcim.get({5, 2}, 4));
  EXPECT_FALSE(mcim.get({5, 2}, 5));
  EXPECT_FALSE(mcim.get({5, 2}, 6));
  EXPECT_FALSE(mcim.get({5, 2}, 7));
  EXPECT_FALSE(mcim.get({5, 2}, 8));

  EXPECT_TRUE(mcim.get({5, 3}, 0));
  EXPECT_FALSE(mcim.get({5, 3}, 1));
  EXPECT_FALSE(mcim.get({5, 3}, 2));
  EXPECT_FALSE(mcim.get({5, 3}, 3));
  EXPECT_FALSE(mcim.get({5, 3}, 4));
  EXPECT_FALSE(mcim.get({5, 3}, 5));
  EXPECT_FALSE(mcim.get({5, 3}, 6));
  EXPECT_FALSE(mcim.get({5, 3}, 7));
  EXPECT_TRUE(mcim.get({5, 3}, 8));
}

// Sum of MCIMs.
//
// Input:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    1    0
// (4,3)  1    0    1    0
// (5,2)  0    1    0    1
// (5,3)  1    0    0    1
//
//       (0)  (1)  (2)  (3)
// (4,2)  1    0    0    1
// (4,3)  1    0    0    1
// (5,2)  0    1    1    0
// (5,3)  0    1    1    0
//
// Expected result:
//       (0)  (1)  (2)  (3)
// (4,2)  1    1    1    1
// (4,3)  1    0    1    1
// (5,2)  0    1    1    1
// (5,3)  1    1    1    1

TEST(MCIM_UnderdimensionedVariables, sum) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 4));

  MCIM mcim1(eq, var);
  mcim1.set({4, 2}, 1);
  mcim1.set({4, 2}, 2);
  mcim1.set({4, 3}, 0);
  mcim1.set({4, 3}, 2);
  mcim1.set({5, 2}, 1);
  mcim1.set({5, 2}, 3);
  mcim1.set({5, 3}, 0);
  mcim1.set({5, 3}, 3);

  MCIM mcim2(eq, var);
  mcim2.set({4, 2}, 0);
  mcim2.set({4, 2}, 3);
  mcim2.set({4, 3}, 0);
  mcim2.set({4, 3}, 3);
  mcim2.set({5, 2}, 1);
  mcim2.set({5, 2}, 2);
  mcim2.set({5, 3}, 1);
  mcim2.set({5, 3}, 2);

  MCIM result = mcim1 + mcim2;

  EXPECT_TRUE(result.get({4, 2}, 0));
  EXPECT_TRUE(result.get({4, 2}, 1));
  EXPECT_TRUE(result.get({4, 2}, 2));
  EXPECT_TRUE(result.get({4, 2}, 3));
  EXPECT_TRUE(result.get({4, 3}, 0));
  EXPECT_FALSE(result.get({4, 3}, 1));
  EXPECT_TRUE(result.get({4, 3}, 2));
  EXPECT_TRUE(result.get({4, 3}, 3));
  EXPECT_FALSE(result.get({5, 2}, 0));
  EXPECT_TRUE(result.get({5, 2}, 1));
  EXPECT_TRUE(result.get({5, 2}, 2));
  EXPECT_TRUE(result.get({5, 2}, 3));
  EXPECT_TRUE(result.get({5, 3}, 0));
  EXPECT_TRUE(result.get({5, 3}, 1));
  EXPECT_TRUE(result.get({5, 3}, 2));
  EXPECT_TRUE(result.get({5, 3}, 3));
}

// Difference of MCIMs.
//
// Input:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    1    0
// (4,3)  1    0    1    0
// (5,2)  0    1    0    1
// (5,3)  1    0    0    1
//
//       (0)  (1)  (2)  (3)
// (4,2)  1    0    0    1
// (4,3)  1    0    0    1
// (5,2)  0    1    1    0
// (5,3)  0    1    1    0
//
// Expected result:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    1    0
// (4,3)  0    0    1    0
// (5,2)  0    0    0    1
// (5,3)  1    0    0    1

TEST(MCIM_UnderdimensionedVariables, difference) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 4));

  MCIM mcim1(eq, var);
  mcim1.set({4, 2}, 1);
  mcim1.set({4, 2}, 2);
  mcim1.set({4, 3}, 0);
  mcim1.set({4, 3}, 2);
  mcim1.set({5, 2}, 1);
  mcim1.set({5, 2}, 3);
  mcim1.set({5, 3}, 0);
  mcim1.set({5, 3}, 3);

  MCIM mcim2(eq, var);
  mcim2.set({4, 2}, 0);
  mcim2.set({4, 2}, 3);
  mcim2.set({4, 3}, 0);
  mcim2.set({4, 3}, 3);
  mcim2.set({5, 2}, 1);
  mcim2.set({5, 2}, 2);
  mcim2.set({5, 3}, 1);
  mcim2.set({5, 3}, 2);

  MCIM result = mcim1 - mcim2;

  EXPECT_FALSE(result.get({4, 2}, 0));
  EXPECT_TRUE(result.get({4, 2}, 1));
  EXPECT_TRUE(result.get({4, 2}, 2));
  EXPECT_FALSE(result.get({4, 2}, 3));
  EXPECT_FALSE(result.get({4, 3}, 0));
  EXPECT_FALSE(result.get({4, 3}, 1));
  EXPECT_TRUE(result.get({4, 3}, 2));
  EXPECT_FALSE(result.get({4, 3}, 3));
  EXPECT_FALSE(result.get({5, 2}, 0));
  EXPECT_FALSE(result.get({5, 2}, 1));
  EXPECT_FALSE(result.get({5, 2}, 2));
  EXPECT_TRUE(result.get({5, 2}, 3));
  EXPECT_TRUE(result.get({5, 3}, 0));
  EXPECT_FALSE(result.get({5, 3}, 1));
  EXPECT_FALSE(result.get({5, 3}, 2));
  EXPECT_TRUE(result.get({5, 3}, 3));
}

// Input:
//       (0)  (1)  (2)  (3)  (4)  (5)  (6)  (7)  (8)
// (4,2)  0    1    0    0    0    1    1    1    1
// (4,3)  0    0    1    0    0    1    0    0    1
// (5,2)  0    0    0    1    0    0    1    0    1
// (5,3)  0    0    0    0    1    0    0    1    1
//
// Expected result:
// {1, 2, 3, 4, 5, 6, 7, 8}

TEST(MCIM_UnderdimensionedVariables, flattenRows) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 9));

  MCIM mcim(eq, var);
  mcim.set({4, 2}, 1);
  mcim.set({4, 3}, 2);
  mcim.set({5, 2}, 3);
  mcim.set({5, 3}, 4);
  mcim.set({4, 2}, 5);
  mcim.set({4, 3}, 5);
  mcim.set({4, 2}, 6);
  mcim.set({5, 2}, 6);
  mcim.set({4, 2}, 7);
  mcim.set({5, 3}, 7);
  mcim.set({4, 2}, 8);
  mcim.set({4, 3}, 8);
  mcim.set({5, 2}, 8);
  mcim.set({5, 3}, 8);

  IndexSet flattened = mcim.flattenRows();

  EXPECT_FALSE(flattened.contains(0));
  EXPECT_TRUE(flattened.contains(1));
  EXPECT_TRUE(flattened.contains(2));
  EXPECT_TRUE(flattened.contains(3));
  EXPECT_TRUE(flattened.contains(4));
  EXPECT_TRUE(flattened.contains(5));
  EXPECT_TRUE(flattened.contains(6));
  EXPECT_TRUE(flattened.contains(7));
  EXPECT_TRUE(flattened.contains(8));
}

// Input:
//       (0)  (1)  (2)  (3)
// (4,1)  0    0    0    0
// (4,2)  1    0    0    0
// (4,3)  0    1    0    0
// (5,1)  0    0    1    0
// (5,2)  0    0    0    1
// (5,3)  1    1    0    0
// (6,1)  1    0    1    0
// (6,2)  1    0    0    1
// (6,3)  1    1    1    1
//
// Expected result:
// {(4,2), (4,3), (5,1), (5,2), (5,3), (6,1), (6,2), (6,3)}

TEST(MCIM_UnderdimensionedVariables, flattenColumns) {
  MultidimensionalRange eq({Range(4, 7), Range(1, 4)});

  MultidimensionalRange var(Range(0, 4));

  MCIM mcim(eq, var);
  mcim.set({4, 2}, 0);
  mcim.set({4, 3}, 1);
  mcim.set({5, 1}, 2);
  mcim.set({5, 2}, 3);
  mcim.set({5, 3}, 0);
  mcim.set({5, 3}, 1);
  mcim.set({6, 1}, 0);
  mcim.set({6, 1}, 2);
  mcim.set({6, 2}, 0);
  mcim.set({6, 2}, 3);
  mcim.set({6, 3}, 0);
  mcim.set({6, 3}, 1);
  mcim.set({6, 3}, 2);
  mcim.set({6, 3}, 3);

  IndexSet flattened = mcim.flattenColumns();

  EXPECT_FALSE(flattened.contains(Point({4, 1})));
  EXPECT_TRUE(flattened.contains(Point({4, 2})));
  EXPECT_TRUE(flattened.contains(Point({4, 3})));
  EXPECT_TRUE(flattened.contains(Point({5, 1})));
  EXPECT_TRUE(flattened.contains(Point({5, 2})));
  EXPECT_TRUE(flattened.contains(Point({5, 3})));
  EXPECT_TRUE(flattened.contains(Point({6, 1})));
  EXPECT_TRUE(flattened.contains(Point({6, 2})));
  EXPECT_TRUE(flattened.contains(Point({6, 3})));
}

// Filter a MCIM by row.
//
// Input:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    0    1
// (4,3)  1    0    1    0
// (5,2)  0    1    0    1
// (5,3)  1    0    1    0
//
// {(4,2), (5,3)}
//
// Expected result:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    0    1
// (4,3)  0    0    0    0
// (5,2)  0    0    0    0
// (5,3)  1    0    1    0

TEST(MCIM_UnderdimensionedVariables, rowsFilter) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 4));

  MCIM mcim(eq, var);
  mcim.set({4, 2}, 1);
  mcim.set({4, 2}, 3);
  mcim.set({4, 3}, 0);
  mcim.set({4, 3}, 2);
  mcim.set({5, 2}, 1);
  mcim.set({5, 2}, 3);
  mcim.set({5, 3}, 0);
  mcim.set({5, 3}, 2);

  IndexSet filter;
  filter += Point({4, 2});
  filter += Point({5, 3});

  MCIM result = mcim.filterRows(filter);

  EXPECT_FALSE(result.get({4, 2}, 0));
  EXPECT_TRUE(result.get({4, 2}, 1));
  EXPECT_FALSE(result.get({4, 2}, 2));
  EXPECT_TRUE(result.get({4, 2}, 3));

  EXPECT_FALSE(result.get({4, 3}, 0));
  EXPECT_FALSE(result.get({4, 3}, 1));
  EXPECT_FALSE(result.get({4, 3}, 2));
  EXPECT_FALSE(result.get({4, 3}, 3));

  EXPECT_FALSE(result.get({5, 2}, 0));
  EXPECT_FALSE(result.get({5, 2}, 1));
  EXPECT_FALSE(result.get({5, 2}, 2));
  EXPECT_FALSE(result.get({5, 2}, 3));

  EXPECT_TRUE(result.get({5, 3}, 0));
  EXPECT_FALSE(result.get({5, 3}, 1));
  EXPECT_TRUE(result.get({5, 3}, 2));
  EXPECT_FALSE(result.get({5, 3}, 3));
}

// Filter a MCIM by column.
//
// Input:
//       (0)  (1)  (2)  (3)
// (4,2)  0    1    0    1
// (4,3)  1    0    1    0
// (5,2)  0    1    0    1
// (5,3)  1    0    1    0
//
// {0, 3}
//
// Expected result:
//       (0)  (1)  (2)  (3)
// (4,2)  0    0    0    1
// (4,3)  1    0    0    0
// (5,2)  0    0    0    1
// (5,3)  1    0    0    0

TEST(MCIM_UnderdimensionedVariables, columnsFilter) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var(Range(0, 4));

  MCIM mcim(eq, var);
  mcim.set({4, 2}, 1);
  mcim.set({4, 2}, 3);
  mcim.set({4, 3}, 0);
  mcim.set({4, 3}, 2);
  mcim.set({5, 2}, 1);
  mcim.set({5, 2}, 3);
  mcim.set({5, 3}, 0);
  mcim.set({5, 3}, 2);

  IndexSet filter;
  filter += 0;
  filter += 3;

  MCIM result = mcim.filterColumns(filter);

  EXPECT_FALSE(result.get({4, 2}, 0));
  EXPECT_FALSE(result.get({4, 2}, 1));
  EXPECT_FALSE(result.get({4, 2}, 2));
  EXPECT_TRUE(result.get({4, 2}, 3));

  EXPECT_TRUE(result.get({4, 3}, 0));
  EXPECT_FALSE(result.get({4, 3}, 1));
  EXPECT_FALSE(result.get({4, 3}, 2));
  EXPECT_FALSE(result.get({4, 3}, 3));

  EXPECT_FALSE(result.get({5, 2}, 0));
  EXPECT_FALSE(result.get({5, 2}, 1));
  EXPECT_FALSE(result.get({5, 2}, 2));
  EXPECT_TRUE(result.get({5, 2}, 3));

  EXPECT_TRUE(result.get({5, 3}, 0));
  EXPECT_FALSE(result.get({5, 3}, 1));
  EXPECT_FALSE(result.get({5, 3}, 2));
  EXPECT_FALSE(result.get({5, 3}, 3));
}

//===----------------------------------------------------------------------===//
// Underdimensioned equations
//===----------------------------------------------------------------------===//

TEST(MCIM_UnderdimensionedEquations, indexesIterator) {
  MultidimensionalRange eq({Range(4, 6), Range(2, 4)});

  MultidimensionalRange var({Range(0, 2), Range(0, 3)});

  MCIM mcim(eq, var);

  std::vector<std::pair<Point, Point>> actual;

  for (auto [equation, variable] :
       llvm::make_range(mcim.indicesBegin(), mcim.indicesEnd())) {
    actual.emplace_back(equation, variable);
  }

  std::vector<std::pair<Point, Point>> expected;

  for (auto equation : eq) {
    for (auto variable : var) {
      expected.push_back(std::make_pair(equation, variable));
    }
  }

  ASSERT_THAT(actual, testing::UnorderedElementsAreArray(expected.begin(),
                                                         expected.end()));
}

// Try setting to true the 4 vertices of the matrix.
//
//     (0,0)  (0,1)  (1,0)  (1,1)  (2,0)  (2,1)  (3,0)  (3,1)
// (3)   1      0      0      0      0      0      0      1
// (4)   0      0      0      0      0      0      0      0
// (5)   0      0      0      0      0      0      0      0
// (6)   1      0      0      0      0      0      0      1

TEST(MCIM_UnderdimensionedEquations, set) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 4), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set(3, {0, 0});
  mcim.set(3, {3, 1});
  mcim.set(6, {0, 0});
  mcim.set(6, {3, 1});

  EXPECT_TRUE(mcim.get(3, {0, 0}));
  EXPECT_FALSE(mcim.get(3, {0, 1}));
  EXPECT_FALSE(mcim.get(3, {1, 0}));
  EXPECT_FALSE(mcim.get(3, {1, 1}));
  EXPECT_FALSE(mcim.get(3, {2, 0}));
  EXPECT_FALSE(mcim.get(3, {2, 1}));
  EXPECT_FALSE(mcim.get(3, {3, 0}));
  EXPECT_TRUE(mcim.get(3, {3, 1}));

  EXPECT_FALSE(mcim.get(4, {0, 0}));
  EXPECT_FALSE(mcim.get(4, {0, 1}));
  EXPECT_FALSE(mcim.get(4, {1, 0}));
  EXPECT_FALSE(mcim.get(4, {1, 1}));
  EXPECT_FALSE(mcim.get(4, {2, 0}));
  EXPECT_FALSE(mcim.get(4, {2, 1}));
  EXPECT_FALSE(mcim.get(4, {3, 0}));
  EXPECT_FALSE(mcim.get(4, {3, 1}));

  EXPECT_FALSE(mcim.get(5, {0, 0}));
  EXPECT_FALSE(mcim.get(5, {0, 1}));
  EXPECT_FALSE(mcim.get(5, {1, 0}));
  EXPECT_FALSE(mcim.get(5, {1, 1}));
  EXPECT_FALSE(mcim.get(5, {2, 0}));
  EXPECT_FALSE(mcim.get(5, {2, 1}));
  EXPECT_FALSE(mcim.get(5, {3, 0}));
  EXPECT_FALSE(mcim.get(5, {3, 1}));

  EXPECT_TRUE(mcim.get(6, {0, 0}));
  EXPECT_FALSE(mcim.get(6, {0, 1}));
  EXPECT_FALSE(mcim.get(6, {1, 0}));
  EXPECT_FALSE(mcim.get(6, {1, 1}));
  EXPECT_FALSE(mcim.get(6, {2, 0}));
  EXPECT_FALSE(mcim.get(6, {2, 1}));
  EXPECT_FALSE(mcim.get(6, {3, 0}));
  EXPECT_TRUE(mcim.get(6, {3, 1}));
}

// Sum of MCIMs.
//
// Input:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      1      0
// (4)   1      0      1      0
// (5)   0      1      0      1
// (6)   1      0      0      1
//
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   1      0      0      1
// (4)   1      0      0      1
// (5)   0      1      1      0
// (6)   0      1      1      0
//
// Expected result:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   1      1      1      1
// (4)   1      0      1      1
// (5)   0      1      1      1
// (6)   1      1      1      1

TEST(MCIM_UnderdimensionedEquations, sum) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim1(eq, var);
  mcim1.set(3, {0, 1});
  mcim1.set(3, {1, 0});
  mcim1.set(4, {0, 0});
  mcim1.set(4, {1, 0});
  mcim1.set(5, {0, 1});
  mcim1.set(5, {1, 1});
  mcim1.set(6, {0, 0});
  mcim1.set(6, {1, 1});

  MCIM mcim2(eq, var);
  mcim2.set(3, {0, 0});
  mcim2.set(3, {1, 1});
  mcim2.set(4, {0, 0});
  mcim2.set(4, {1, 1});
  mcim2.set(5, {0, 1});
  mcim2.set(5, {1, 0});
  mcim2.set(6, {0, 1});
  mcim2.set(6, {1, 0});

  MCIM result = mcim1 + mcim2;

  EXPECT_TRUE(result.get(3, {0, 0}));
  EXPECT_TRUE(result.get(3, {0, 1}));
  EXPECT_TRUE(result.get(3, {1, 0}));
  EXPECT_TRUE(result.get(3, {1, 1}));
  EXPECT_TRUE(result.get(4, {0, 0}));
  EXPECT_FALSE(result.get(4, {0, 1}));
  EXPECT_TRUE(result.get(4, {1, 0}));
  EXPECT_TRUE(result.get(4, {1, 1}));
  EXPECT_FALSE(result.get(5, {0, 0}));
  EXPECT_TRUE(result.get(5, {0, 1}));
  EXPECT_TRUE(result.get(5, {1, 0}));
  EXPECT_TRUE(result.get(5, {1, 1}));
  EXPECT_TRUE(result.get(6, {0, 0}));
  EXPECT_TRUE(result.get(6, {0, 1}));
  EXPECT_TRUE(result.get(6, {1, 0}));
  EXPECT_TRUE(result.get(6, {1, 1}));
}

// Difference of MCIMs.
//
// Input:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      1      0
// (4)   1      0      1      0
// (5)   0      1      0      1
// (6)   1      0      0      1
//
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   1      0      0      1
// (4)   1      0      0      1
// (5)   0      1      1      0
// (6)   0      1      1      0
//
// Expected result:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      1      0
// (4)   0      0      1      0
// (5)   0      0      0      1
// (6)   1      0      0      1

TEST(MCIM_UnderdimensionedEquations, difference) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim1(eq, var);
  mcim1.set(3, {0, 1});
  mcim1.set(3, {1, 0});
  mcim1.set(4, {0, 0});
  mcim1.set(4, {1, 0});
  mcim1.set(5, {0, 1});
  mcim1.set(5, {1, 1});
  mcim1.set(6, {0, 0});
  mcim1.set(6, {1, 1});

  MCIM mcim2(eq, var);
  mcim2.set(3, {0, 0});
  mcim2.set(3, {1, 1});
  mcim2.set(4, {0, 0});
  mcim2.set(4, {1, 1});
  mcim2.set(5, {0, 1});
  mcim2.set(5, {1, 0});
  mcim2.set(6, {0, 1});
  mcim2.set(6, {1, 0});

  MCIM result = mcim1 - mcim2;

  EXPECT_FALSE(result.get(3, {0, 0}));
  EXPECT_TRUE(result.get(3, {0, 1}));
  EXPECT_TRUE(result.get(3, {1, 0}));
  EXPECT_FALSE(result.get(3, {1, 1}));
  EXPECT_FALSE(result.get(4, {0, 0}));
  EXPECT_FALSE(result.get(4, {0, 1}));
  EXPECT_TRUE(result.get(4, {1, 0}));
  EXPECT_FALSE(result.get(4, {1, 1}));
  EXPECT_FALSE(result.get(5, {0, 0}));
  EXPECT_FALSE(result.get(5, {0, 1}));
  EXPECT_FALSE(result.get(5, {1, 0}));
  EXPECT_TRUE(result.get(5, {1, 1}));
  EXPECT_TRUE(result.get(6, {0, 0}));
  EXPECT_FALSE(result.get(6, {0, 1}));
  EXPECT_FALSE(result.get(6, {1, 0}));
  EXPECT_TRUE(result.get(6, {1, 1}));
}

// Input:
//     (0,0)  (0,1)  (1,0)  (1,1)  (2,0)  (2,1)  (3,0)  (3,1)  (4,0)  (4,1)
// (3)   0      1      0      0      0      0      1      1      1      1
// (4)   0      0      1      0      0      0      1      0      0      1
// (5)   0      0      0      1      0      0      0      1      0      1
// (6)   0      0      0      0      1      0      0      0      1      1
//
// Expected result:
// {(0,1), (1,0), (1,1), (2,0), (3,0), (3,1), (4,0), (4,1)}

TEST(MCIM_UnderdimensionedEquations, flattenRows) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 5), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set(3, {0, 1});
  mcim.set(3, {3, 0});
  mcim.set(3, {3, 1});
  mcim.set(3, {4, 0});
  mcim.set(3, {4, 1});
  mcim.set(4, {1, 0});
  mcim.set(4, {3, 0});
  mcim.set(4, {4, 1});
  mcim.set(5, {1, 1});
  mcim.set(5, {3, 1});
  mcim.set(5, {4, 1});
  mcim.set(6, {2, 0});
  mcim.set(6, {4, 0});
  mcim.set(6, {4, 1});

  IndexSet flattened = mcim.flattenRows();

  EXPECT_FALSE(flattened.contains(Point({0, 0})));
  EXPECT_TRUE(flattened.contains(Point({0, 1})));
  EXPECT_TRUE(flattened.contains(Point({1, 0})));
  EXPECT_TRUE(flattened.contains(Point({1, 1})));
  EXPECT_TRUE(flattened.contains(Point({2, 0})));
  EXPECT_FALSE(flattened.contains(Point({2, 1})));
  EXPECT_TRUE(flattened.contains(Point({3, 0})));
  EXPECT_TRUE(flattened.contains(Point({3, 1})));
  EXPECT_TRUE(flattened.contains(Point({4, 0})));
  EXPECT_TRUE(flattened.contains(Point({4, 1})));
}

// Input:
//      (0,0)  (0,1)  (1,0)  (1,1)
// (3)    0      0      0      0
// (4)    1      0      0      0
// (5)    0      1      0      0
// (6)    0      0      1      0
// (7)    0      0      0      1
// (8)    1      1      0      0
// (9)    1      0      1      0
// (10)   1      0      0      1
// (11)   1      1      1      1
//
// Expected result:
// {4, 5, 6, 7, 8, 9, 10, 11}

TEST(MCIM_UnderdimensionedEquations, flattenColumns) {
  MultidimensionalRange eq(Range(3, 12));

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set(4, {0, 0});
  mcim.set(5, {0, 1});
  mcim.set(6, {1, 0});
  mcim.set(7, {1, 1});
  mcim.set(8, {0, 0});
  mcim.set(8, {0, 1});
  mcim.set(9, {0, 0});
  mcim.set(9, {1, 0});
  mcim.set(10, {0, 0});
  mcim.set(10, {1, 1});
  mcim.set(11, {0, 0});
  mcim.set(11, {0, 1});
  mcim.set(11, {1, 0});
  mcim.set(11, {1, 1});

  IndexSet flattened = mcim.flattenColumns();

  EXPECT_FALSE(flattened.contains(3));
  EXPECT_TRUE(flattened.contains(4));
  EXPECT_TRUE(flattened.contains(5));
  EXPECT_TRUE(flattened.contains(6));
  EXPECT_TRUE(flattened.contains(7));
  EXPECT_TRUE(flattened.contains(8));
  EXPECT_TRUE(flattened.contains(9));
  EXPECT_TRUE(flattened.contains(10));
  EXPECT_TRUE(flattened.contains(11));
}

// Filter a MCIM by row.
//
// Input:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      0      1
// (4)   1      0      1      0
// (5)   0      1      0      1
// (6)   1      0      1      0
//
// {3, 6}
//
// Expected result:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      0      1
// (4)   0      0      0      0
// (5)   0      0      0      0
// (6)   1      0      1      0

TEST(MCIM_UnderdimensionedEquations, rowsFilter) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set(3, {0, 1});
  mcim.set(3, {1, 1});
  mcim.set(4, {0, 0});
  mcim.set(4, {1, 0});
  mcim.set(5, {0, 1});
  mcim.set(5, {1, 1});
  mcim.set(6, {0, 0});
  mcim.set(6, {1, 0});

  IndexSet filter;
  filter += 3;
  filter += 6;

  MCIM result = mcim.filterRows(filter);

  EXPECT_FALSE(result.get(3, {0, 0}));
  EXPECT_TRUE(result.get(3, {0, 1}));
  EXPECT_FALSE(result.get(3, {1, 0}));
  EXPECT_TRUE(result.get(3, {1, 1}));

  EXPECT_FALSE(result.get(4, {0, 0}));
  EXPECT_FALSE(result.get(4, {0, 1}));
  EXPECT_FALSE(result.get(4, {1, 0}));
  EXPECT_FALSE(result.get(4, {1, 1}));

  EXPECT_FALSE(result.get(5, {0, 0}));
  EXPECT_FALSE(result.get(5, {0, 1}));
  EXPECT_FALSE(result.get(5, {1, 0}));
  EXPECT_FALSE(result.get(5, {1, 1}));

  EXPECT_TRUE(result.get(6, {0, 0}));
  EXPECT_FALSE(result.get(6, {0, 1}));
  EXPECT_TRUE(result.get(6, {1, 0}));
  EXPECT_FALSE(result.get(6, {1, 1}));
}

// Filter a MCIM by column.
//
// Input:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      1      0      1
// (4)   1      0      1      0
// (5)   0      1      0      1
// (6)   1      0      1      0
//
// {(0,0), (1,1)}
//
// Expected result:
//     (0,0)  (0,1)  (1,0)  (1,1)
// (3)   0      0      0      1
// (4)   1      0      0      0
// (5)   0      0      0      1
// (6)   1      0      0      0

TEST(MCIM_UnderdimensionedEquations, columnsFilter) {
  MultidimensionalRange eq(Range(3, 7));

  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  MCIM mcim(eq, var);
  mcim.set(3, {0, 1});
  mcim.set(3, {1, 1});
  mcim.set(4, {0, 0});
  mcim.set(4, {1, 0});
  mcim.set(5, {0, 1});
  mcim.set(5, {1, 1});
  mcim.set(6, {0, 0});
  mcim.set(6, {1, 0});

  IndexSet filter;
  filter += Point({0, 0});
  filter += Point({1, 1});

  MCIM result = mcim.filterColumns(filter);

  EXPECT_FALSE(result.get(3, {0, 0}));
  EXPECT_FALSE(result.get(3, {0, 1}));
  EXPECT_FALSE(result.get(3, {1, 0}));
  EXPECT_TRUE(result.get(3, {1, 1}));

  EXPECT_TRUE(result.get(4, {0, 0}));
  EXPECT_FALSE(result.get(4, {0, 1}));
  EXPECT_FALSE(result.get(4, {1, 0}));
  EXPECT_FALSE(result.get(4, {1, 1}));

  EXPECT_FALSE(result.get(5, {0, 0}));
  EXPECT_FALSE(result.get(5, {0, 1}));
  EXPECT_FALSE(result.get(5, {1, 0}));
  EXPECT_TRUE(result.get(5, {1, 1}));

  EXPECT_TRUE(result.get(6, {0, 0}));
  EXPECT_FALSE(result.get(6, {0, 1}));
  EXPECT_FALSE(result.get(6, {1, 0}));
  EXPECT_FALSE(result.get(6, {1, 1}));
}

//===----------------------------------------------------------------------===//
// Accesses reaching indices outside the variable space
//===----------------------------------------------------------------------===//

static std::unique_ptr<AccessFunction>
buildRangeAccess(mlir::MLIRContext *context, uint64_t numOfDimensions,
                 Range range) {
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 1> results;
  results.push_back(std::make_unique<DimensionAccessRange>(context, range));
  return AccessFunction::build(context, numOfDimensions, results);
}

// The equations access the whole array, but only part of it belongs to the
// variable space.
TEST(MCIM_PartialAccesses, applyConstantAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var(Range(0, 2));

  MCIM mcim(eq, var);
  mcim.apply(*buildRangeAccess(&context, 1, Range(0, 3)));

  MCIM expected(eq, var);

  for (Point::data_type equation = 0; equation < 2; ++equation) {
    for (Point::data_type variable = 0; variable < 2; ++variable) {
      expected.set(Point(equation), Point(variable));
    }
  }

  EXPECT_EQ(mcim, expected);

  MCIM copy(mcim);
  EXPECT_EQ(copy, expected);
}

// The same, with each equation accessing different indices.
TEST(MCIM_PartialAccesses, applyGenericAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var({Range(0, 2), Range(0, 1)});

  // x[i, 0:2]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> results;
  results.push_back(std::make_unique<DimensionAccessDimension>(&context, 0));
  results.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 2)));

  auto access = AccessFunction::build(&context, 1, results);
  ASSERT_FALSE(access->isa<AccessFunctionConstant>());

  MCIM mcim(eq, var);
  mcim.apply(*access);

  MCIM expected(eq, var);
  expected.set(Point(0), {0, 0});
  expected.set(Point(1), {1, 0});

  EXPECT_EQ(mcim, expected);

  MCIM copy(mcim);
  EXPECT_EQ(copy, expected);
}

TEST(MCIM_PartialAccesses, setVariableSpace) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var(Range(0, 3));

  MCIM mcim(eq, var);
  mcim.apply(*buildRangeAccess(&context, 1, Range(0, 3)));
  mcim.setVariableSpace(
      std::make_shared<const IndexSet>(MultidimensionalRange(Range(1, 3))));

  MCIM expected(eq, MultidimensionalRange(Range(1, 3)));

  for (Point::data_type equation = 0; equation < 2; ++equation) {
    for (Point::data_type variable = 1; variable < 3; ++variable) {
      expected.set(Point(equation), Point(variable));
    }
  }

  EXPECT_EQ(mcim, expected);

  MCIM copy(mcim);
  EXPECT_EQ(copy, expected);
}

// The points are filtered according to their variable indices, also when the
// equations and the variables have a different rank.
TEST(MCIM_PartialAccesses, setVariableSpacePoints) {
  MultidimensionalRange eq({Range(0, 2), Range(0, 2)});
  MultidimensionalRange var(Range(0, 3));

  MCIM mcim(eq, var);
  mcim.set({0, 0}, Point(0));
  mcim.set({0, 1}, Point(1));
  mcim.set({1, 1}, Point(2));
  mcim.setVariableSpace(
      std::make_shared<const IndexSet>(MultidimensionalRange(Range(1, 3))));

  MCIM expected(eq, MultidimensionalRange(Range(1, 3)));
  expected.set({0, 1}, Point(1));
  expected.set({1, 1}, Point(2));

  EXPECT_EQ(mcim, expected);
}

// Removing the matrix of an access function from the one of a different access
// function removes only the points that both of them contain, as in the
// removal of the matched elements of a tridiagonal system.
TEST(MCIM_AccessFunctions, differenceWithShiftedAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(2, 10));
  MultidimensionalRange var(Range(0, 10));

  auto buildShiftedAccess = [&](int64_t offset) {
    mlir::AffineExpr dim = mlir::getAffineDimExpr(0, &context);
    return AccessFunction::build(mlir::AffineMap::get(1, 0, dim + offset));
  };

  // x[i - 2], x[i - 1] and x[i].
  MCIM incidence(eq, var);

  for (int64_t offset = -2; offset <= 0; ++offset) {
    incidence.apply(*buildShiftedAccess(offset));
  }

  // x[i - 2].
  MCIM matched(eq, var);
  matched.apply(*buildShiftedAccess(-2));

  MCIM result = incidence - matched;

  for (Point::data_type equation = 2; equation < 10; ++equation) {
    for (Point::data_type variable = 0; variable < 10; ++variable) {
      bool expected = variable == equation - 1 || variable == equation;
      EXPECT_EQ(result.get(Point(equation), Point(variable)), expected)
          << "equation " << equation << ", variable " << variable;
    }
  }
}

// Removing part of the indices accessed by each equation keeps the other ones.
TEST(MCIM_AccessFunctions, differenceWithPartiallyOverlappingAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  // x[i, 0:2]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> rangeResults;
  rangeResults.push_back(
      std::make_unique<DimensionAccessDimension>(&context, 0));
  rangeResults.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 2)));

  MCIM incidence(eq, var);
  incidence.apply(*AccessFunction::build(&context, 1, rangeResults));

  // x[i, 1]
  mlir::AffineExpr dim = mlir::getAffineDimExpr(0, &context);
  mlir::AffineExpr one = mlir::getAffineConstantExpr(1, &context);

  MCIM removed(eq, var);
  removed.apply(
      *AccessFunction::build(mlir::AffineMap::get(1, 0, {dim, one}, &context)));

  MCIM result = incidence - removed;

  MCIM expected(eq, var);
  expected.set(Point(0), {0, 0});
  expected.set(Point(1), {1, 0});

  EXPECT_EQ(result, expected);
}

TEST(MCIM_AccessFunctions, differenceBetweenPointsAndGroup) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 3));
  MultidimensionalRange var(Range(0, 3));

  MCIM points(eq, var);
  points.set(Point(0), Point(0));
  points.set(Point(1), Point(2));

  // x[i]
  MCIM removed(eq, var);
  removed.apply(*AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineDimExpr(0, &context))));

  MCIM result = points - removed;

  MCIM expected(eq, var);
  expected.set(Point(1), Point(2));

  EXPECT_EQ(result, expected);
}

// Removing an explicit point from a range access keeps the other indices
// accessed by the same equation.
TEST(MCIM_AccessFunctions, differenceBetweenGroupAndPoints) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  // x[i, 0:2]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> rangeResults;
  rangeResults.push_back(
      std::make_unique<DimensionAccessDimension>(&context, 0));
  rangeResults.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 2)));

  MCIM incidence(eq, var);
  incidence.apply(*AccessFunction::build(&context, 1, rangeResults));

  MCIM removed(eq, var);
  removed.set(Point(0), {0, 1});

  MCIM result = incidence - removed;

  MCIM expected(eq, var);
  expected.set(Point(0), {0, 0});
  expected.set(Point(1), {1, 0});
  expected.set(Point(1), {1, 1});

  EXPECT_EQ(result, expected);
}

// Unsetting a point of a range access keeps the other indices accessed by the
// same equation.
TEST(MCIM_AccessFunctions, unsetRangeAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var({Range(0, 2), Range(0, 2)});

  // x[i, 0:2]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> rangeResults;
  rangeResults.push_back(
      std::make_unique<DimensionAccessDimension>(&context, 0));
  rangeResults.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 2)));

  MCIM mcim(eq, var);
  mcim.apply(*AccessFunction::build(&context, 1, rangeResults));
  mcim.unset(Point(0), {0, 1});

  MCIM expected(eq, var);
  expected.set(Point(0), {0, 0});
  expected.set(Point(1), {1, 0});
  expected.set(Point(1), {1, 1});

  EXPECT_EQ(mcim, expected);
}

// Unsetting a point not belonging to a group keeps the group.
TEST(MCIM_AccessFunctions, unsetPointNotInGroup) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 3));
  MultidimensionalRange var(Range(0, 3));

  // x[i]
  auto access = AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineDimExpr(0, &context)));

  MCIM mcim(eq, var);
  mcim.apply(*access);
  mcim.unset(Point(0), Point(1));

  MCIM expected(eq, var);
  expected.apply(*access);

  EXPECT_EQ(mcim, expected);
}

// Unsetting a point of a constant access keeps the other equations.
TEST(MCIM_AccessFunctions, unsetAffineConstantAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 3));
  MultidimensionalRange var(Range(0, 3));

  // x[1]
  MCIM mcim(eq, var);
  mcim.apply(*AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineConstantExpr(1, &context))));

  mcim.unset(Point(1), Point(1));

  MCIM expected(eq, var);
  expected.set(Point(0), Point(1));
  expected.set(Point(2), Point(1));

  EXPECT_EQ(mcim, expected);
}

// Unsetting a point removes it from all the groups and from the explicit
// points, and keeps the other ones.
TEST(MCIM_AccessFunctions, unsetMultipleGroupsAndPoints) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 3));
  MultidimensionalRange var(Range(0, 3));
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);

  // x[i], x[i - 1] and two explicit points.
  MCIM mcim(eq, var);
  mcim.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0)));
  mcim.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0 - 1)));
  mcim.set(Point(0), Point(2));
  mcim.set(Point(1), Point(2));

  mcim.unset(Point(1), Point(0));
  mcim.unset(Point(1), Point(2));

  MCIM expected(eq, var);
  expected.set(Point(0), Point(0));
  expected.set(Point(0), Point(2));
  expected.set(Point(1), Point(1));
  expected.set(Point(2), Point(1));
  expected.set(Point(2), Point(2));

  EXPECT_EQ(mcim, expected);
}

// The intersection of two groups with the same access function keeps their
// common keys.
TEST(MCIM_AccessFunctions, intersectSameAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 4));
  MultidimensionalRange var(Range(0, 4));

  // x[i]
  auto access = AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineDimExpr(0, &context)));

  MCIM lhs(eq, var);
  lhs.apply(MultidimensionalRange(Range(0, 3)), *access);

  MCIM rhs(eq, var);
  rhs.apply(MultidimensionalRange(Range(1, 4)), *access);

  MCIM expected(eq, var);
  expected.apply(MultidimensionalRange(Range(1, 3)), *access);

  EXPECT_EQ(lhs.intersect(rhs), expected);
}

// The intersection of the matrices of two access functions keeps the points
// where they coincide.
TEST(MCIM_AccessFunctions, intersectDifferentAccesses) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 4));
  MultidimensionalRange var(Range(0, 8));
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);

  // x[i] and x[2 * i], both accessing 0 for i = 0.
  MCIM lhs(eq, var);
  lhs.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0)));

  MCIM rhs(eq, var);
  rhs.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0 * 2)));

  MCIM expected(eq, var);
  expected.set(Point(0), Point(0));

  EXPECT_EQ(lhs.intersect(rhs), expected);
  EXPECT_EQ(rhs.intersect(lhs), expected);
}

// The intersection of the matrices of two shifted access functions is empty.
TEST(MCIM_AccessFunctions, intersectShiftedAccesses) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(1, 4));
  MultidimensionalRange var(Range(0, 4));
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);

  MCIM lhs(eq, var);
  lhs.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0)));

  MCIM rhs(eq, var);
  rhs.apply(*AccessFunction::build(mlir::AffineMap::get(1, 0, d0 - 1)));

  EXPECT_TRUE(lhs.intersect(rhs).empty());
}

// The intersection of a range access with another access keeps only the
// indices accessed by both.
TEST(MCIM_AccessFunctions, intersectRangeAccess) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 2));
  MultidimensionalRange var({Range(0, 2), Range(0, 3)});

  // x[i, 0:3]
  llvm::SmallVector<std::unique_ptr<DimensionAccess>, 2> rangeResults;
  rangeResults.push_back(
      std::make_unique<DimensionAccessDimension>(&context, 0));
  rangeResults.push_back(
      std::make_unique<DimensionAccessRange>(&context, Range(0, 3)));

  MCIM lhs(eq, var);
  lhs.apply(*AccessFunction::build(&context, 1, rangeResults));

  // x[i, 1]
  mlir::AffineExpr d0 = mlir::getAffineDimExpr(0, &context);
  mlir::AffineExpr one = mlir::getAffineConstantExpr(1, &context);

  MCIM rhs(eq, var);
  rhs.apply(
      *AccessFunction::build(mlir::AffineMap::get(1, 0, {d0, one}, &context)));

  MCIM expected(eq, var);
  expected.set(Point(0), {0, 1});
  expected.set(Point(1), {1, 1});

  EXPECT_EQ(lhs.intersect(rhs), expected);
  EXPECT_EQ(rhs.intersect(lhs), expected);
}

// The explicit points are kept if they belong to the other matrix, either as
// explicit points or within its groups.
TEST(MCIM_AccessFunctions, intersectPoints) {
  mlir::MLIRContext context;
  MultidimensionalRange eq(Range(0, 3));
  MultidimensionalRange var(Range(0, 3));

  MCIM lhs(eq, var);
  lhs.set(Point(0), Point(0));
  lhs.set(Point(1), Point(2));
  lhs.set(Point(2), Point(0));

  // x[i] and an explicit point.
  MCIM rhs(eq, var);
  rhs.apply(*AccessFunction::build(
      mlir::AffineMap::get(1, 0, mlir::getAffineDimExpr(0, &context))));
  rhs.set(Point(2), Point(0));

  MCIM expected(eq, var);
  expected.set(Point(0), Point(0));
  expected.set(Point(2), Point(0));

  EXPECT_EQ(lhs.intersect(rhs), expected);
  EXPECT_EQ(rhs.intersect(lhs), expected);
}
