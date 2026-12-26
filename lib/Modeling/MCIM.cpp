#include "marco/Modeling/MCIM.h"
#include "marco/Modeling/AccessFunction.h"
#include "marco/Modeling/AccessFunctionAffineConstant.h"
#include "marco/Modeling/AccessFunctionConstant.h"
#include "marco/Modeling/AccessFunctionRotoTranslation.h"
#include "marco/Modeling/LocalMatchingSolutions.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include <numeric>

using namespace ::marco;
using namespace ::marco::modeling;
using namespace ::marco::modeling::internal;

//===----------------------------------------------------------------------===//
// MCIM iterator
//===----------------------------------------------------------------------===//

namespace marco::modeling::internal {
MCIM::IndicesIterator::IndicesIterator(
    const IndexSet &equationRange, const IndexSet &variableRange,
    llvm::function_ref<IndexSet::const_point_iterator(const IndexSet &)>
        initFunction)
    : eqCurrentIt(initFunction(equationRange)), eqEndIt(equationRange.end()),
      varBeginIt(variableRange.begin()),
      varCurrentIt(initFunction(variableRange)), varEndIt(variableRange.end()) {
  assert(eqCurrentIt == eqEndIt || varCurrentIt != varEndIt);
}

bool MCIM::IndicesIterator::operator==(const MCIM::IndicesIterator &it) const {
  return eqCurrentIt == it.eqCurrentIt && eqEndIt == it.eqEndIt &&
         varBeginIt == it.varBeginIt && varCurrentIt == it.varCurrentIt &&
         varEndIt == it.varEndIt;
}

bool MCIM::IndicesIterator::operator!=(const MCIM::IndicesIterator &it) const {
  return eqCurrentIt != it.eqCurrentIt || eqEndIt != it.eqEndIt ||
         varBeginIt != it.varBeginIt || varCurrentIt != it.varCurrentIt ||
         varEndIt != it.varEndIt;
}

MCIM::IndicesIterator &MCIM::IndicesIterator::operator++() {
  advance();
  return *this;
}

MCIM::IndicesIterator MCIM::IndicesIterator::operator++(int) {
  auto temp = *this;
  advance();
  return temp;
}

MCIM::IndicesIterator::value_type MCIM::IndicesIterator::operator*() const {
  return std::make_pair(*eqCurrentIt, *varCurrentIt);
}

void MCIM::IndicesIterator::advance() {
  if (eqCurrentIt == eqEndIt) {
    return;
  }

  ++varCurrentIt;

  if (varCurrentIt == varEndIt) {
    ++eqCurrentIt;

    if (eqCurrentIt == eqEndIt) {
      return;
    }

    varCurrentIt = varBeginIt;
  }
}
} // namespace marco::modeling::internal

//===----------------------------------------------------------------------===//
// MCIM
//===----------------------------------------------------------------------===//

namespace {
/// Get the equations whose accessed indices all belong to the variable space,
/// and which can thus be represented by a group. Groups can't represent the
/// equations accessing only part of their indices within the space, so the
/// accesses of those equations are added to the given points.
IndexSet getGroupKeys(const IndexSet &equations, const AccessFunction &access,
                      const IndexSet &variableSpace, IndexSet &points) {
  if (variableSpace.contains(access.map(equations))) {
    return equations;
  }

  if (access.isa<AccessFunctionRotoTranslation>() ||
      access.isa<AccessFunctionAffineConstant>()) {
    // Each equation accesses only one index.
    return access.inverseMap(access.map(equations).intersect(variableSpace),
                             equations);
  }

  if (access.isa<AccessFunctionConstant>()) {
    // All the equations access the same indices.
    IndexSet accessed = access.map(equations).intersect(variableSpace);

    for (const MultidimensionalRange &equationsRange :
         llvm::make_range(equations.rangesBegin(), equations.rangesEnd())) {
      for (const MultidimensionalRange &variablesRange :
           llvm::make_range(accessed.rangesBegin(), accessed.rangesEnd())) {
        points += equationsRange.append(variablesRange);
      }
    }

    return {};
  }

  IndexSet keys;

  for (Point equation : equations) {
    IndexSet accessed = access.map(equation);

    if (variableSpace.contains(accessed)) {
      keys += equation;
    } else {
      for (Point variable : accessed.intersect(variableSpace)) {
        points += equation.append(variable);
      }
    }
  }

  return keys;
}
} // namespace

namespace marco::modeling::internal {
MCIM::MCIM(MultidimensionalRange equationSpace,
           MultidimensionalRange variableSpace)
    : MCIM(std::make_shared<const IndexSet>(std::move(equationSpace)),
           std::make_shared<const IndexSet>(std::move(variableSpace))) {}

MCIM::MCIM(IndexSet equationSpace, IndexSet variableSpace)
    : MCIM(std::make_shared<const IndexSet>(std::move(equationSpace)),
           std::make_shared<const IndexSet>(std::move(variableSpace))) {}

MCIM::MCIM(std::shared_ptr<const IndexSet> equationSpace,
           std::shared_ptr<const IndexSet> variableSpace)
    : equationSpace(std::move(equationSpace)),
      variableSpace(std::move(variableSpace)) {}

MCIM::MCIM(const MCIM &other)
    : equationSpace(other.equationSpace), variableSpace(other.variableSpace),
      points(other.points) {
  for (const auto &group : other.groups) {
    addGroup(group->clone());
  }
}

MCIM::MCIM(MCIM &&other) = default;

MCIM::~MCIM() = default;

MCIM &MCIM::operator=(const MCIM &other) {
  MCIM result(other);
  swap(*this, result);
  return *this;
}

MCIM &MCIM::operator=(MCIM &&other) = default;

void swap(MCIM &first, MCIM &second) {
  using std::swap;
  swap(first.equationSpace, second.equationSpace);
  swap(first.variableSpace, second.variableSpace);
  swap(first.groups, second.groups);
  swap(first.points, second.points);
}

const IndexSet &MCIM::getEquationSpace() const { return *equationSpace; }

void MCIM::setEquationSpace(std::shared_ptr<const IndexSet> newEquationSpace) {
  assert(newEquationSpace->rank() == getEquationSpace().rank() &&
         "New equation space must have the same rank as the current one");

  equationSpace = newEquationSpace;
  std::vector<std::unique_ptr<MCIMGroup>> newGroups;

  for (auto &group : groups) {
    IndexSet newKeys = group->getKeys().intersect(*newEquationSpace);

    if (!newKeys.empty()) {
      group->setKeys(std::move(newKeys));
      newGroups.push_back(std::move(group));
    }
  }

  groups = std::move(newGroups);
  IndexSet newPoints;

  for (const MultidimensionalRange &multidimRange :
       llvm::make_range(points.rangesBegin(), points.rangesEnd())) {
    llvm::SmallVector<Range> ranges;

    IndexSet intersection = newEquationSpace->intersect(
        multidimRange.takeFirstDimensions(newEquationSpace->rank()));

    for (const MultidimensionalRange &intersectionMultidimRange :
         llvm::make_range(intersection.rangesBegin(),
                          intersection.rangesEnd())) {
      newPoints +=
          intersectionMultidimRange.append(multidimRange.takeLastDimensions(
              points.rank() - newEquationSpace->rank()));
    }
  }

  points = std::move(newPoints);
}

const IndexSet &MCIM::getVariableSpace() const { return *variableSpace; }

void MCIM::setVariableSpace(std::shared_ptr<const IndexSet> newVariableSpace) {
  assert(newVariableSpace->rank() == getVariableSpace().rank() &&
         "New equation space must have the same rank as the current one");

  variableSpace = newVariableSpace;
  IndexSet newPoints;

  for (const MultidimensionalRange &multidimRange :
       llvm::make_range(points.rangesBegin(), points.rangesEnd())) {
    // The variable indices are the last dimensions of the points.
    size_t equationRank = points.rank() - newVariableSpace->rank();

    IndexSet intersection = newVariableSpace->intersect(
        multidimRange.takeLastDimensions(newVariableSpace->rank()));

    for (const MultidimensionalRange &intersectionMultidimRange :
         llvm::make_range(intersection.rangesBegin(),
                          intersection.rangesEnd())) {
      newPoints += multidimRange.takeFirstDimensions(equationRank)
                       .append(intersectionMultidimRange);
    }
  }

  std::vector<std::unique_ptr<MCIMGroup>> newGroups;

  for (auto &group : groups) {
    IndexSet newKeys =
        getGroupKeys(group->getKeys(), group->getAccessFunction(),
                     *newVariableSpace, newPoints);

    if (!newKeys.empty()) {
      group->setKeys(std::move(newKeys));
      newGroups.push_back(std::move(group));
    }
  }

  groups = std::move(newGroups);
  points = std::move(newPoints);
}

bool MCIM::operator==(const MCIM &rhs) const {
  if (getEquationSpace() != rhs.getEquationSpace()) {
    return false;
  }

  if (getVariableSpace() != rhs.getVariableSpace()) {
    return false;
  }

  auto indices = llvm::make_range(indicesBegin(), indicesEnd());

  for (const auto &[equation, variable] : indices) {
    if (get(equation, variable) != rhs.get(equation, variable)) {
      return false;
    }
  }

  return true;
}

bool MCIM::operator!=(const MCIM &rhs) const {
  if (getEquationSpace() != rhs.getEquationSpace()) {
    return true;
  }

  if (getVariableSpace() != rhs.getVariableSpace()) {
    return true;
  }

  auto indices = llvm::make_range(indicesBegin(), indicesEnd());

  for (const auto &[equation, variable] : indices) {
    if (get(equation, variable) != rhs.get(equation, variable)) {
      return true;
    }
  }

  return false;
}

MCIM::IndicesIterator MCIM::indicesBegin() const {
  return IndicesIterator(getEquationSpace(), getVariableSpace(),
                         [](const IndexSet &range) { return range.begin(); });
}

MCIM::IndicesIterator MCIM::indicesEnd() const {
  return IndicesIterator(getEquationSpace(), getVariableSpace(),
                         [](const IndexSet &range) { return range.end(); });
}

MCIM &MCIM::operator+=(const MCIM &rhs) {
  assert(getEquationSpace() == rhs.getEquationSpace() &&
         "Different equation ranges");

  assert(getVariableSpace() == rhs.getVariableSpace() &&
         "Different variable ranges");

  for (const auto &group : rhs.groups) {
    apply(group->getKeys(), group->getAccessFunction());
  }

  for (Point otherPoint : rhs.points) {
    Point equation = otherPoint.takeFront(getEquationSpace().rank());
    Point variable = otherPoint.takeBack(getVariableSpace().rank());
    set(equation, variable);
  }

  assert(std::all_of(rhs.indicesBegin(), rhs.indicesEnd(),
                     [&](std::pair<Point, Point> coordinates) {
                       if (rhs.get(coordinates.first, coordinates.second)) {
                         return get(coordinates.first, coordinates.second);
                       }

                       return true;
                     }) &&
         "Not all points were correctly added");

  return *this;
}

MCIM MCIM::operator+(const MCIM &rhs) const {
  MCIM result = *this;
  result += rhs;
  return result;
}

MCIM &MCIM::operator-=(const MCIM &rhs) {
  assert(getEquationSpace() == rhs.getEquationSpace() &&
         "Different equation ranges");

  assert(getVariableSpace() == rhs.getVariableSpace() &&
         "Different variable ranges");

  std::vector<std::unique_ptr<MCIMGroup>> oldGroups;
  swap(oldGroups, groups);

  // The points of the removed keys that are not removed themselves, as when
  // the removed and the kept values of an equation have different access
  // functions.
  IndexSet keptPoints;

  for (auto &rhsGroup : rhs.groups) {
    for (auto &group : oldGroups) {
      keptPoints += group->removeKeysWithAccessedValues(
          rhsGroup->getKeys(), rhsGroup->getAccessFunction());
    }
  }

  for (auto &group : oldGroups) {
    if (!group->empty()) {
      // Remove the keys that overlap with the extra points.
      for (const MultidimensionalRange &range :
           llvm::make_range(rhs.points.rangesBegin(), rhs.points.rangesEnd())) {
        MultidimensionalRange equations =
            range.takeFirstDimensions(rhs.getEquationSpace().rank());

        MultidimensionalRange variables =
            range.takeLastDimensions(rhs.getVariableSpace().rank());

        keptPoints += group->removeKeysWithValues(IndexSet(equations),
                                                  IndexSet(variables));
      }
    }

    if (!group->empty()) {
      addGroup(std::move(group));
    }
  }

  // Keep the points of the removed keys. The ones belonging to the removed
  // matrix are removed together with the other explicit points.
  points += keptPoints;
  points -= rhs.points;

  // Remove the points belonging to the groups of the removed matrix.
  if (!rhs.groups.empty()) {
    IndexSet removedPoints;

    for (Point point : points) {
      Point equation = point.takeFront(getEquationSpace().rank());
      Point variable = point.takeBack(getVariableSpace().rank());

      if (rhs.get(equation, variable)) {
        removedPoints += point;
      }
    }

    points -= removedPoints;
  }

  assert(std::all_of(rhs.indicesBegin(), rhs.indicesEnd(),
                     [&](std::pair<Point, Point> coordinates) {
                       if (rhs.get(coordinates.first, coordinates.second)) {
                         return !get(coordinates.first, coordinates.second);
                       }

                       return true;
                     }) &&
         "Not all points were correctly removed");

  return *this;
}

MCIM MCIM::operator-(const MCIM &rhs) const {
  MCIM result = *this;
  result -= rhs;
  return result;
}

MCIM MCIM::intersect(const MCIM &other) const {
  assert(getEquationSpace() == other.getEquationSpace() &&
         "Different equation ranges");

  assert(getVariableSpace() == other.getVariableSpace() &&
         "Different variable ranges");

  MCIM result(equationSpace, variableSpace);

  for (const auto &group : groups) {
    const AccessFunction &access = group->getAccessFunction();

    for (const auto &otherGroup : other.groups) {
      IndexSet keys = group->getKeys().intersect(otherGroup->getKeys());

      if (keys.empty()) {
        continue;
      }

      const AccessFunction &otherAccess = otherGroup->getAccessFunction();

      if (access == otherAccess) {
        result.apply(keys, access);
        continue;
      }

      for (Point key : group->getCandidateKeys(keys, otherAccess)) {
        IndexSet values = access.map(key).intersect(otherAccess.map(key));
        MultidimensionalRange keyRange(key);

        for (const MultidimensionalRange &range :
             llvm::make_range(values.rangesBegin(), values.rangesEnd())) {
          result.points += keyRange.append(range);
        }
      }
    }
  }

  // The explicit points belonging to the other matrix.
  result.points += points.intersect(other.points);

  auto belongsToGroups = [&](const MCIM &mcim, const Point &point) {
    Point equation = point.takeFront(getEquationSpace().rank());
    Point variable = point.takeBack(getVariableSpace().rank());

    return llvm::any_of(mcim.groups, [&](const auto &group) {
      return group->has(equation, variable);
    });
  };

  for (Point point : points - other.points) {
    if (belongsToGroups(other, point)) {
      result.points += point;
    }
  }

  for (Point point : other.points - points) {
    if (belongsToGroups(*this, point)) {
      result.points += point;
    }
  }

  return result;
}

void MCIM::apply(const AccessFunction &access) {
  apply(getEquationSpace(), access);
}

void MCIM::apply(const MultidimensionalRange &equations,
                 const AccessFunction &access) {
  assert(getEquationSpace().contains(equations));
  apply(IndexSet(equations), access);
}

void MCIM::apply(const IndexSet &equations, const AccessFunction &access) {
  assert(getEquationSpace().contains(equations));

  IndexSet filteredEquations =
      getGroupKeys(equations, access, getVariableSpace(), points);

  if (!filteredEquations.empty()) {
    auto groupIt =
        std::find_if(groups.begin(), groups.end(),
                     [&access](const std::unique_ptr<MCIMGroup> &group) {
                       return group->getAccessFunction() == access;
                     });

    if (groupIt != groups.end()) {
      (*groupIt)->addKeys(filteredEquations);
    } else {
      auto &group = addGroup(MCIMGroup::build(access));
      group.addKeys(filteredEquations);
    }
  }
}

bool MCIM::get(const Point &equation, const Point &variable) const {
  assert(getEquationSpace().contains(equation) &&
         "Equation indices don't belong to the equation ranges");

  assert(getVariableSpace().contains(variable) &&
         "Variable indices don't belong to the variable ranges");

  if (points.contains(equation.append(variable))) {
    return true;
  }

  return llvm::any_of(groups, [&](const std::unique_ptr<MCIMGroup> &group) {
    return group->has(equation, variable);
  });
}

void MCIM::set(const Point &equation, const Point &variable) {
  assert(getEquationSpace().contains(equation) &&
         "Equation indices don't belong to the equation ranges");

  assert(getVariableSpace().contains(variable) &&
         "Variable indices don't belong to the variable ranges");

  bool anyGroupSet = false;

  for (auto &group : groups) {
    anyGroupSet |= group->set(equation, variable);
  }

  if (!anyGroupSet) {
    points += equation.append(variable);
  }
}

void MCIM::unset(const Point &equation, const Point &variable) {
  assert(getEquationSpace().contains(equation) &&
         "Equation indices don't belong to the equation ranges");

  assert(getVariableSpace().contains(variable) &&
         "Variable indices don't belong to the variable ranges");

  std::vector<std::unique_ptr<MCIMGroup>> oldGroups;
  swap(oldGroups, groups);

  // A group can't remove a single value of a key, so the keys accessing the
  // variable are removed and their other values are kept as explicit points.
  IndexSet keptPoints;

  for (auto &group : oldGroups) {
    keptPoints += group->unset(equation, variable);

    if (!group->empty()) {
      addGroup(std::move(group));
    }
  }

  points += keptPoints;
  points -= equation.append(variable);
}

bool MCIM::empty() const { return groups.empty() && points.empty(); }

void MCIM::clear() {
  groups.clear();
  points.clear();
}

IndexSet MCIM::flattenRows() const {
  IndexSet result;

  for (const auto &group : groups) {
    result += group->getValues();
  }

  result += points.takeLastDimensions(getVariableSpace().rank());
  return result;
}

IndexSet MCIM::flattenColumns() const {
  IndexSet result;

  for (const auto &group : groups) {
    result += group->getKeys();
  }

  result += points.takeFirstDimensions(getEquationSpace().rank());
  return result;
}

MCIM MCIM::filterRows(const IndexSet &filter) const {
  MCIM result(equationSpace, variableSpace);

  for (const auto &group : groups) {
    std::unique_ptr<MCIMGroup> filteredGroup = group->filterKeys(filter);

    if (!filteredGroup->empty()) {
      result.addGroup(std::move(filteredGroup));
    }
  }

  IndexSet rows = points.takeFirstDimensions(getEquationSpace().rank());
  IndexSet filteredRows = rows.intersect(filter);

  if (!filteredRows.empty()) {
    IndexSet enrichedRows = filteredRows.append(getVariableSpace());
    IndexSet filteredPoints = points.intersect(enrichedRows);
    result.points += filteredPoints;
  }

  return result;
}

MCIM MCIM::filterColumns(const IndexSet &filter) const {
  MCIM result(equationSpace, variableSpace);

  for (const auto &group : groups) {
    std::unique_ptr<MCIMGroup> filteredGroup = group->filterValues(filter);

    if (!filteredGroup->empty()) {
      result.addGroup(std::move(filteredGroup));
    }
  }

  IndexSet columns = points.takeLastDimensions(getVariableSpace().rank());
  IndexSet filteredColumns = columns.intersect(filter);

  if (!filteredColumns.empty()) {
    IndexSet enrichedColumns = filteredColumns.prepend(getEquationSpace());
    IndexSet filteredPoints = points.intersect(enrichedColumns);
    result.points += filteredPoints;
  }

  return result;
}

MCIM MCIM::withSpace(std::shared_ptr<const IndexSet> newEquationSpace,
                     std::shared_ptr<const IndexSet> newVariableSpace) const {
  if (empty() || !getEquationSpace().overlaps(*newEquationSpace) ||
      !getVariableSpace().overlaps(*newVariableSpace)) {
    return {newEquationSpace, newVariableSpace};
  }

  if (*newEquationSpace == getEquationSpace() &&
      *newVariableSpace == getVariableSpace()) {
    return {*this};
  }

  MCIM result(newEquationSpace, newVariableSpace);

  auto filterKeysFn = [&](const MCIMGroup &group) -> IndexSet {
    if (!getVariableSpace().contains(*newVariableSpace)) {
      auto filteredGroup = group.filterValues(*newVariableSpace);
      return filteredGroup->getKeys().intersect(*newEquationSpace);
    }

    return group.getKeys().intersect(*newEquationSpace);
  };

  for (const auto &group : groups) {
    IndexSet filteredKeys = filterKeysFn(*group);

    if (!filteredKeys.empty()) {
      auto newGroup = MCIMGroup::build(group->getAccessFunction());
      newGroup->addKeys(filteredKeys);
      result.addGroup(std::move(newGroup));
    }
  }

  if (!result.points.empty()) {
    result.points =
        points.intersect(newEquationSpace->append(*newVariableSpace));
  }

  return result;
}

std::vector<MCIM> MCIM::splitGroups() const {
  std::vector<MCIM> result;

  for (const auto &group : groups) {
    assert(getEquationSpace().contains(group->getKeys()));
    assert(getVariableSpace().contains(group->getValues()));

    auto localSolutions =
        solveLocalMatchingProblem(group->getKeys(), group->getValues(),
                                  group->getAccessFunction().clone());

    for (auto &localSolution : localSolutions) {
      assert(localSolution.getEquationSpace() == group->getKeys());
      assert(localSolution.getVariableSpace() == group->getValues());

      localSolution.equationSpace = equationSpace;
      localSolution.variableSpace = variableSpace;

      result.push_back(std::move(localSolution));
    }
  }

  for (Point point : points) {
    MCIM group(equationSpace, variableSpace);
    Point equation = point.takeFront(getEquationSpace().rank());
    Point variable = point.takeBack(getVariableSpace().rank());
    group.set(equation, variable);
    result.push_back(std::move(group));
  }

  return result;
}

MCIMGroup &MCIM::addGroup(std::unique_ptr<MCIMGroup> group) {
  assert(getEquationSpace().contains(group->getKeys()));
  assert(getVariableSpace().contains(group->getValues()));
  return *groups.emplace_back(std::move(group));
}
} // namespace marco::modeling::internal

namespace {
template <class T>
static size_t numDigits(T value) {
  if (value > -10 && value < 10) {
    return 1;
  }

  size_t digits = 0;

  while (value != 0) {
    value /= 10;
    ++digits;
  }

  return digits;
}
} // namespace

static size_t getRangeMaxColumns(const Range &range) {
  size_t beginDigits = numDigits(range.getBegin());
  size_t endDigits = numDigits(range.getEnd());

  if (range.getBegin() < 0) {
    ++beginDigits;
  }

  if (range.getEnd() < 0) {
    ++endDigits;
  }

  return std::max(beginDigits, endDigits);
}

static size_t getIndicesWidth(const Point &indexes) {
  size_t result = 0;

  for (const auto &index : indexes) {
    result += numDigits(index);

    if (index < 0) {
      ++result;
    }
  }

  return result;
}

static size_t getWrappedIndexesLength(size_t indexesLength,
                                      size_t numberOfIndexes) {
  size_t result = indexesLength;

  result += 1;                   // '(' character
  result += numberOfIndexes - 1; // ',' characters
  result += 1;                   // ')' character

  return result;
}

namespace marco::modeling::internal {
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const MCIM &obj) {
  const IndexSet &equationRanges = obj.getEquationSpace();
  const IndexSet &variableRanges = obj.getVariableSpace();

  // Determine the max widths of the indexes of the equation, so that they
  // will be properly aligned.
  llvm::SmallVector<size_t, 3> equationIndexesCols;

  for (const MultidimensionalRange &range : llvm::make_range(
           equationRanges.rangesBegin(), equationRanges.rangesEnd())) {
    for (size_t i = 0, e = range.rank(); i < e; ++i) {
      equationIndexesCols.push_back(getRangeMaxColumns(range[i]));
    }
  }

  size_t equationIndexesMaxWidth =
      std::accumulate(equationIndexesCols.begin(), equationIndexesCols.end(),
                      static_cast<size_t>(0));

  size_t equationIndexesColumnWidth =
      getWrappedIndexesLength(equationIndexesMaxWidth, equationRanges.rank());

  // Determine the max column width, so that the horizontal spacing is the
  // same among all the items.
  llvm::SmallVector<size_t, 3> variableIndexesCols;

  for (const MultidimensionalRange &range : llvm::make_range(
           variableRanges.rangesBegin(), variableRanges.rangesEnd())) {
    for (size_t i = 0, e = range.rank(); i < e; ++i) {
      variableIndexesCols.push_back(getRangeMaxColumns(range[i]));
    }
  }

  size_t variableIndexesMaxWidth =
      std::accumulate(variableIndexesCols.begin(), variableIndexesCols.end(),
                      static_cast<size_t>(0));

  size_t variableIndexesColumnWidth =
      getWrappedIndexesLength(variableIndexesMaxWidth, variableRanges.rank());

  // Print the spacing of the first line
  for (size_t i = 0, e = equationIndexesColumnWidth; i < e; ++i) {
    os << " ";
  }

  // Print the variable indexes
  for (const auto &variableIndexes : variableRanges) {
    os << " ";
    size_t columnWidth = getIndicesWidth(variableIndexes);

    for (size_t i = columnWidth; i < variableIndexesMaxWidth; ++i) {
      os << " ";
    }

    os << variableIndexes;
  }

  // The first line containing the variable indexes is finished
  os << "\n";

  // Print a line for each equation
  for (const auto &equation : equationRanges) {
    for (size_t i = getIndicesWidth(equation); i < equationIndexesMaxWidth;
         ++i) {
      os << " ";
    }

    os << equation;

    for (const auto &variable : variableRanges) {
      os << " ";

      size_t columnWidth = variableIndexesColumnWidth;
      size_t spacesAfter = (columnWidth - 1) / 2;
      size_t spacesBefore = columnWidth - 1 - spacesAfter;

      for (size_t i = 0; i < spacesBefore; ++i) {
        os << " ";
      }

      os << (obj.get(equation, variable) ? 1 : 0);

      for (size_t i = 0; i < spacesAfter; ++i) {
        os << " ";
      }
    }

    os << "\n";
  }

  return os;
}
} // namespace marco::modeling::internal
