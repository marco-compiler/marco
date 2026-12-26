#include "marco/Modeling/MCIMGroup.h"
#include "marco/Modeling/MCIMGroupAffineConstant.h"
#include "marco/Modeling/MCIMGroupGeneric.h"

using namespace ::marco::modeling;

namespace marco::modeling {
std::unique_ptr<MCIMGroup>
MCIMGroup::build(const AccessFunction &accessFunction) {
  if (auto casted = accessFunction.dyn_cast<AccessFunctionAffineConstant>()) {
    return MCIMGroupAffineConstant::build(*casted);
  }

  return MCIMGroupGeneric::build(accessFunction);
}

MCIMGroup::MCIMGroup(const AccessFunction &accessFunction)
    : accessFunction(accessFunction.clone()) {}

MCIMGroup::MCIMGroup(const MCIMGroup &other)
    : accessFunction(other.accessFunction->clone()) {}

MCIMGroup::~MCIMGroup() = default;

const AccessFunction &MCIMGroup::getAccessFunction() const {
  assert(accessFunction != nullptr && "Access function not set");
  return *accessFunction;
}

IndexSet MCIMGroup::removeValues(const IndexSet &values) {
  return removeKeysWithValues(getKeys(), values);
}

IndexSet MCIMGroup::unset(const Point &key, const Point &value) {
  return removeKeysWithValues(IndexSet(key), IndexSet(value));
}

IndexSet MCIMGroup::removeKeysWithValues(const IndexSet &keys,
                                         const IndexSet &values) {
  const AccessFunction &access = getAccessFunction();

  if (access.isAffine()) {
    // Each key maps to a single point, so the inverse map gives exactly the
    // keys mapping to some of the values, and no other value is left for them.
    removeKeys(access.inverseMap(values, keys.intersect(getKeys())));
    return {};
  }

  return removeKeysWithValuesPointwise(keys,
                                       [&](const Point &) { return values; });
}

IndexSet
MCIMGroup::removeKeysWithAccessedValues(const IndexSet &keys,
                                        const AccessFunction &accessFunction) {
  if (getAccessFunction() == accessFunction) {
    removeKeys(keys);
    return {};
  }

  return removeKeysWithValuesPointwise(
      getCandidateKeys(keys, accessFunction),
      [&](const Point &key) { return accessFunction.map(key); });
}

IndexSet
MCIMGroup::getCandidateKeys(const IndexSet &keys,
                            const AccessFunction &accessFunction) const {
  const AccessFunction &access = getAccessFunction();

  if (access.isKnownDisjoint(accessFunction)) {
    return {};
  }

  IndexSet candidateKeys = keys.intersect(getKeys());

  IndexSet commonValues =
      access.map(candidateKeys).intersect(accessFunction.map(candidateKeys));

  if (commonValues.empty()) {
    return {};
  }

  // The inverse map keeps the keys whose values all belong to the given ones,
  // which are the keys mapping to some of them only when each key maps to a
  // single point, as for the affine access functions.
  for (const AccessFunction *candidateAccess : {&access, &accessFunction}) {
    if (candidateAccess->isAffine()) {
      candidateKeys = candidateAccess->inverseMap(commonValues, candidateKeys);
    }
  }

  return candidateKeys;
}

IndexSet MCIMGroup::removeKeysWithValuesPointwise(
    const IndexSet &keys,
    llvm::function_ref<IndexSet(const Point &)> removedValuesFn) {
  IndexSet removedKeys;
  IndexSet keptPoints;

  for (Point key : keys.intersect(getKeys())) {
    IndexSet values = getAccessFunction().map(key);
    IndexSet removedValues = removedValuesFn(key);

    if (!values.overlaps(removedValues)) {
      continue;
    }

    removedKeys += key;

    IndexSet keptValues = values - removedValues;
    MultidimensionalRange keyRange(key);

    for (const MultidimensionalRange &range :
         llvm::make_range(keptValues.rangesBegin(), keptValues.rangesEnd())) {
      keptPoints += keyRange.append(range);
    }
  }

  removeKeys(removedKeys);
  return keptPoints;
}
} // namespace marco::modeling
