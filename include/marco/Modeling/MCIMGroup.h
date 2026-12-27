#ifndef MARCO_MODELING_MCIMGROUP_H
#define MARCO_MODELING_MCIMGROUP_H

#include "marco/Modeling/AccessFunction.h"
#include "marco/Modeling/IndexSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <memory>

namespace marco::modeling {
class MCIMGroup {
public:
  static std::unique_ptr<MCIMGroup> build(const AccessFunction &accessFunction);

  explicit MCIMGroup(const AccessFunction &accessFunction);

  MCIMGroup(const MCIMGroup &other);

  virtual ~MCIMGroup();

  [[nodiscard]] virtual std::unique_ptr<MCIMGroup> clone() const = 0;

  const AccessFunction &getAccessFunction() const;

  virtual bool empty() const = 0;

  virtual IndexSet getKeys() const = 0;

  virtual bool hasKey(const Point &key) const = 0;

  virtual void setKeys(IndexSet newKeys) = 0;

  virtual void addKeys(const IndexSet &newKeys) = 0;

  virtual void removeKeys(const IndexSet &removedKeys) = 0;

  virtual IndexSet getValues() const = 0;

  virtual bool hasValue(const Point &point) const = 0;

  /// Remove the keys mapping to some of the given values. Return the other
  /// points (key, value) of the removed keys, which the group can't represent
  /// anymore.
  virtual IndexSet removeValues(const IndexSet &values);

  /// Check if a (key, value) pair belongs to the group.
  virtual bool has(const Point &key, const Point &value) const = 0;

  /// Check if a (key, value) pair is allowed in group, and if so, add it.
  virtual bool set(const Point &key, const Point &value) = 0;

  /// Remove a key if it maps to the given value. Return the other points
  /// (key, value) of the key, which the group can't represent anymore.
  virtual IndexSet unset(const Point &key, const Point &value);

  /// Remove the keys of the group, among the given ones, that map to some of
  /// the given values. Return the other points (key, value) of the removed
  /// keys, which the group can't represent anymore.
  virtual IndexSet removeKeysWithValues(const IndexSet &keys,
                                        const IndexSet &values);

  /// Remove the keys of the group, among the given ones, that map to some of
  /// the values the given access function maps them to. Return the other
  /// points (key, value) of the removed keys, which the group can't represent
  /// anymore.
  virtual IndexSet
  removeKeysWithAccessedValues(const IndexSet &keys,
                               const AccessFunction &accessFunction);

  /// Get the keys of the group, among the given ones, that may map to some of
  /// the values the given access function maps them to. Some of the returned
  /// keys may map to none of them.
  IndexSet getCandidateKeys(const IndexSet &keys,
                            const AccessFunction &accessFunction) const;

  /// Get a new group with only the keys, and the associated values, that are
  /// also part of the filter.
  virtual std::unique_ptr<MCIMGroup>
  filterKeys(const IndexSet &filter) const = 0;

  /// Get a new group with only the values, and the associated keys, that are
  /// also part of the filter.
  virtual std::unique_ptr<MCIMGroup>
  filterValues(const IndexSet &filter) const = 0;

protected:
  /// Remove the keys of the group, among the given ones, that map to some of
  /// the values given for each of them by a function, by checking the keys
  /// one by one. Return the other points (key, value) of the removed keys.
  IndexSet removeKeysWithValuesPointwise(
      const IndexSet &keys,
      llvm::function_ref<IndexSet(const Point &)> removedValuesFn);

private:
  std::unique_ptr<AccessFunction> accessFunction;
};
} // namespace marco::modeling

#endif // MARCO_MODELING_MCIMGROUP_H
