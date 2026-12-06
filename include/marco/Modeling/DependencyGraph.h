#ifndef MARCO_MODELING_CYCLES_H
#define MARCO_MODELING_CYCLES_H

#include "marco/Modeling/ArrayEquationsDependencyGraph.h"
#include "marco/Modeling/Dumpable.h"
#include "marco/Modeling/IndexSet.h"
#include "marco/Modeling/SCC.h"
#include "mlir/IR/Threading.h"
#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/SCCIterator.h"

namespace marco::modeling {
namespace internal::dependency {
template <typename EquationDescriptor, typename Access>
class PathDependency {
public:
  PathDependency(EquationDescriptor equation, IndexSet equationIndices,
                 Access writeAccess, IndexSet writtenVariableIndices,
                 Access readAccess, IndexSet readVariableIndices)
      : equation(equation), equationIndices(std::move(equationIndices)),
        writeAccess(std::move(writeAccess)),
        writtenVariableIndices(std::move(writtenVariableIndices)),
        readAccess(std::move(readAccess)),
        readVariableIndices(std::move(readVariableIndices)) {}

  EquationDescriptor equation;
  IndexSet equationIndices;
  Access writeAccess;
  IndexSet writtenVariableIndices;
  Access readAccess;
  IndexSet readVariableIndices;
};

template <typename EquationDescriptor, typename Access>
class Path {
private:
  using Dependency = PathDependency<EquationDescriptor, Access>;
  using Container = llvm::SmallVector<Dependency, 3>;

public:
  using iterator = typename Container::iterator;
  using const_iterator = typename Container::const_iterator;

  using reverse_iterator = typename Container::reverse_iterator;

  using const_reverse_iterator = typename Container::const_reverse_iterator;

  [[nodiscard]] size_t size() const { return equations.size(); }

  [[nodiscard]] iterator begin() { return equations.begin(); }

  [[nodiscard]] const_iterator begin() const { return equations.begin(); }

  [[nodiscard]] iterator end() { return equations.end(); }

  [[nodiscard]] const_iterator end() const { return equations.end(); }

  [[nodiscard]] reverse_iterator rbegin() { return equations.rbegin(); }

  [[nodiscard]] const_reverse_iterator rbegin() const {
    return equations.rbegin();
  }

  [[nodiscard]] reverse_iterator rend() { return equations.rend(); }

  [[nodiscard]] const_reverse_iterator rend() const { return equations.rend(); }

  Dependency &operator[](size_t index) { return equations[index]; }

  const Dependency &operator[](size_t index) const { return equations[index]; }

  Dependency &back() { return equations.back(); }

  const Dependency &back() const { return equations.back(); }

  Path operator+(Dependency equation) {
    Path result(*this);
    result += std::move(equation);
    return result;
  }

  Path &operator+=(Dependency equation) {
    equations.push_back(std::move(equation));
    return *this;
  }

  Path withoutLast(size_t n) const {
    assert(n <= equations.size());

    Path result;
    result.closed = closed;
    auto it = equations.begin();

    for (size_t i = 0, e = equations.size() - n; i < e; ++i) {
      result.equations.push_back(*it);
      ++it;
    }

    return result;
  }

  /// Whether the last equation of the path depends on the first one.
  [[nodiscard]] bool isClosed() const { return closed; }

  void setClosed(bool value) { closed = value; }

private:
  Container equations;
  bool closed{true};
};

template <typename EquationDescriptor, typename Access>
class CyclicEquation {
public:
  CyclicEquation(EquationDescriptor equation, IndexSet equationIndices,
                 Access writeAccess, IndexSet writtenVariableIndices,
                 Access readAccess, IndexSet readVariableIndices)
      : equation(equation), equationIndices(std::move(equationIndices)),
        writeAccess(std::move(writeAccess)),
        writtenVariableIndices(std::move(writtenVariableIndices)),
        readAccess(std::move(readAccess)),
        readVariableIndices(std::move(readVariableIndices)) {}

  EquationDescriptor equation;
  IndexSet equationIndices;
  Access writeAccess;
  IndexSet writtenVariableIndices;
  Access readAccess;
  IndexSet readVariableIndices;
};

template <typename EquationDescriptor>
class ReducedEquationView {
public:
  ReducedEquationView(EquationDescriptor equation, IndexSet indices)
      : equation(equation), indices(std::move(indices)) {}

  [[nodiscard]] EquationDescriptor operator*() const { return equation; }

  [[nodiscard]] const IndexSet &getIndices() const { return indices; }

private:
  EquationDescriptor equation;
  IndexSet indices;
};
} // namespace internal::dependency
} // namespace marco::modeling

namespace llvm {
template <typename EquationDescriptor>
struct DenseMapInfo<marco::modeling::internal::dependency::ReducedEquationView<
    EquationDescriptor>> {
  using Key = marco::modeling::internal::dependency::ReducedEquationView<
      EquationDescriptor>;

  static Key getEmptyKey() {
    return {DenseMapInfo<EquationDescriptor>::getEmptyKey(),
            DenseMapInfo<marco::modeling::IndexSet>::getEmptyKey()};
  }

  static Key getTombstoneKey() {
    return {DenseMapInfo<EquationDescriptor>::getTombstoneKey(),
            DenseMapInfo<marco::modeling::IndexSet>::getTombstoneKey()};
  }

  static unsigned getHashValue(const Key &val) {
    return llvm::hash_combine(*val, val.getIndices());
  }

  static bool isEqual(const Key &lhs, const Key &rhs) {
    return DenseMapInfo<EquationDescriptor>::isEqual(*lhs, *rhs) &&
           DenseMapInfo<marco::modeling::IndexSet>::isEqual(lhs.getIndices(),
                                                            rhs.getIndices());
  }
};
} // namespace llvm

namespace marco::modeling {
namespace internal::dependency_graph {
template <typename EquationView>
class SCC {
public:
  using Container = llvm::SmallVector<EquationView>;
  using const_iterator = typename Container::const_iterator;

  llvm::ArrayRef<EquationView> getEquations() const { return equations; }

  void addEquation(EquationView equation) {
    equations.push_back(std::move(equation));
  }

  const_iterator begin() const { return equations.begin(); }

  const_iterator end() const { return equations.end(); }

  bool empty() const { return equations.empty(); }

private:
  Container equations;
};
} // namespace internal::dependency_graph

template <typename VariableProperty, typename EquationProperty>
class DependencyGraph {
public:
  using ArrayDependencyGraph =
      ArrayEquationsDependencyGraph<VariableProperty, EquationProperty>;

  using Variable = typename ArrayDependencyGraph::Variable;
  using Equation = typename ArrayDependencyGraph::Equation;

  using EquationDescriptor = typename ArrayDependencyGraph::EquationDescriptor;

  using AccessProperty = typename ArrayDependencyGraph::AccessProperty;
  using Access = typename ArrayDependencyGraph::Access;

  using WriteInfo = typename ArrayDependencyGraph::WriteInfo;
  using WritesMap = typename ArrayDependencyGraph::WritesMap;

  using PathDependency =
      internal::dependency::PathDependency<EquationDescriptor, Access>;

  using Path = internal::dependency::Path<EquationDescriptor, Access>;

  using CyclicEquation =
      internal::dependency::CyclicEquation<EquationDescriptor, Access>;

  using Cycle = llvm::SmallVector<CyclicEquation, 3>;

  using EquationView =
      internal::dependency::ReducedEquationView<EquationDescriptor>;

  using SCC = internal::dependency_graph::SCC<EquationView>;

  using CachedAccesses =
      llvm::DenseMap<EquationDescriptor, llvm::SmallVector<Access>>;

  using PathsByEquation =
      llvm::DenseMap<EquationDescriptor, llvm::SmallVector<size_t, 4>>;

private:
  mlir::MLIRContext *context;
  ArrayDependencyGraph arrayDependencyGraph;

public:
  explicit DependencyGraph(mlir::MLIRContext *context)
      : context(context), arrayDependencyGraph(context) {}

  [[nodiscard]] mlir::MLIRContext *getContext() const {
    assert(context != nullptr);
    return context;
  }

  void addEquations(llvm::ArrayRef<EquationProperty> equations) {
    arrayDependencyGraph.addEquations(equations);
  }

  EquationProperty &operator[](EquationDescriptor descriptor) {
    return arrayDependencyGraph[descriptor];
  }

  const EquationProperty &operator[](EquationDescriptor descriptor) const {
    return arrayDependencyGraph[descriptor];
  }

  llvm::SmallVector<Cycle, 3> getEquationsCycles() const {
    auto SCCs = arrayDependencyGraph.getSCCs();

    // The cycles of each array SCC are computed in parallel and then merged
    // according to the order of the SCCs.
    llvm::SmallVector<llvm::SmallVector<Cycle, 3>, 0> cyclesPerSCC(SCCs.size());

    auto processFn = [&](size_t sccIndex) {
      const typename ArrayDependencyGraph::SCC &scc = SCCs[sccIndex];
      llvm::SmallVector<Cycle, 3> &result = cyclesPerSCC[sccIndex];

      auto writesMap =
          arrayDependencyGraph.getWritesMap(scc.begin(), scc.end());

      CachedAccesses cachedWriteAccesses;
      CachedAccesses cachedReadAccesses;

      for (EquationDescriptor equationDescriptor : scc) {
        const auto &equation =
            arrayDependencyGraph.getEquation(equationDescriptor);

        for (auto &access : equation.getWrites()) {
          cachedWriteAccesses[equationDescriptor].push_back(std::move(access));
        }

        // Prefer affine write access functions.
        llvm::sort(cachedWriteAccesses[equationDescriptor],
                   [](const Access &first, const Access &second) {
                     return first.getAccessFunction().isAffine() &&
                            !second.getAccessFunction().isAffine();
                   });

        for (auto &access : equation.getReads()) {
          cachedReadAccesses[equationDescriptor].push_back(std::move(access));
        }

        // Prefer invertible read access functions.
        llvm::sort(cachedWriteAccesses[equationDescriptor],
                   [](const Access &first, const Access &second) {
                     return first.getAccessFunction().isInvertible() &&
                            !second.getAccessFunction().isInvertible();
                   });
      }

      llvm::SmallVector<Path, 3> allPaths;
      llvm::DenseMap<EquationDescriptor, IndexSet> visitedEquationIndices;

      for (const EquationDescriptor &equationDescriptor : scc) {
        getEquationsCycles(allPaths, writesMap, cachedWriteAccesses,
                           cachedReadAccesses, visitedEquationIndices,
                           equationDescriptor);
      }

      for (Path &path : allPaths) {
        Cycle cyclicEquations;

        for (PathDependency &dependency : path) {
          cyclicEquations.push_back(CyclicEquation(
              dependency.equation, std::move(dependency.equationIndices),
              std::move(dependency.writeAccess),
              std::move(dependency.writtenVariableIndices),
              std::move(dependency.readAccess),
              std::move(dependency.readVariableIndices)));
        }

        result.push_back(std::move(cyclicEquations));
      }
    };

    mlir::parallelFor(getContext(), 0, SCCs.size(), processFn);

    llvm::SmallVector<Cycle, 3> result;

    for (llvm::SmallVector<Cycle, 3> &cycles : cyclesPerSCC) {
      for (Cycle &cycle : cycles) {
        result.push_back(std::move(cycle));
      }
    }

    return result;
  }

  llvm::SmallVector<SCC> getSCCs() const {
    const auto SCCs = arrayDependencyGraph.getSCCs();

    // The SCCs obtained from each array SCC are computed in parallel and then
    // merged according to the order of the array SCCs.
    llvm::SmallVector<llvm::SmallVector<SCC>, 0> sccsPerArraySCC(SCCs.size());

    auto processFn = [&](size_t sccIndex) {
      const typename ArrayDependencyGraph::SCC &scc = SCCs[sccIndex];
      llvm::SmallVector<SCC> &result = sccsPerArraySCC[sccIndex];

      auto writesMap =
          arrayDependencyGraph.getWritesMap(scc.begin(), scc.end());

      CachedAccesses cachedWriteAccesses;
      CachedAccesses cachedReadAccesses;

      for (EquationDescriptor equationDescriptor : scc) {
        const auto &equation =
            arrayDependencyGraph.getEquation(equationDescriptor);

        for (auto &access : equation.getWrites()) {
          cachedWriteAccesses[equationDescriptor].push_back(std::move(access));
        }

        // Prefer affine write access functions.
        llvm::sort(cachedWriteAccesses[equationDescriptor],
                   [](const Access &first, const Access &second) {
                     return first.getAccessFunction().isAffine() &&
                            !second.getAccessFunction().isAffine();
                   });

        for (auto &access : equation.getReads()) {
          cachedReadAccesses[equationDescriptor].push_back(std::move(access));
        }

        // Prefer invertible read access functions.
        llvm::sort(cachedWriteAccesses[equationDescriptor],
                   [](const Access &first, const Access &second) {
                     return first.getAccessFunction().isInvertible() &&
                            !second.getAccessFunction().isInvertible();
                   });
      }

      llvm::SmallVector<Path, 3> cycles;
      llvm::SmallVector<Path, 3> openPaths;
      llvm::DenseMap<EquationDescriptor, IndexSet> visitedEquationIndices;

      for (const EquationDescriptor &equationDescriptor : scc) {
        getEquationsCycles(cycles, writesMap, cachedWriteAccesses,
                           cachedReadAccesses, visitedEquationIndices,
                           equationDescriptor, &openPaths);
      }

      llvm::SmallVector<Path, 3> partitionedCycles;
      PathsByEquation partitionedCyclesIndex;

      for (Path &cycle : cycles) {
        addCycleAndSplit(partitionedCycles, partitionedCyclesIndex,
                         std::move(cycle));
      }

      // The paths reaching already visited equations are not cycles on their
      // own, but their edges may connect different cycles. Adding them to the
      // partitions graph allows to merge such cycles into a unique SCC.
      // The open paths share most of their edges, as all of them start from
      // the root of the traversal. Each edge is thus added only once.
      for (Path &openEdge : getUniqueEdges(openPaths)) {
        addCycleAndSplit(partitionedCycles, partitionedCyclesIndex,
                         std::move(openEdge));
      }

      assert(checkEquationsPartitioning(partitionedCycles) &&
             "Found overlapping and non-equal equation indices");

      using PartitionsGraph =
          internal::dependency::SingleEntryWeaklyConnectedDigraph<EquationView>;

      using Partition = typename PartitionsGraph::VertexDescriptor;
      PartitionsGraph partitionsGraph;
      llvm::DenseMap<EquationView, Partition> partitionsMap;

      // Add the nodes.
      for (const Path &path : partitionedCycles) {
        for (const PathDependency &pathDependency : path) {
          EquationView equationView(pathDependency.equation,
                                    pathDependency.equationIndices);

          if (!partitionsMap.contains(equationView)) {
            auto vertexDescriptor = partitionsGraph.addVertex(equationView);
            partitionsMap[equationView] = vertexDescriptor;
          }
        }
      }

      // Add the edges.
      for (const Path &path : partitionedCycles) {
        EquationView first(path[0].equation, path[0].equationIndices);
        EquationView source = first;

        for (size_t i = 1, e = path.size(); i < e; ++i) {
          EquationView destination(path[i].equation, path[i].equationIndices);
          partitionsGraph.addEdge(partitionsMap[source],
                                  partitionsMap[destination]);
          source = std::move(destination);
        }

        if (path.isClosed()) {
          partitionsGraph.addEdge(partitionsMap[source], partitionsMap[first]);
        }
      }

      // Create the cyclic SCCs.
      auto sccBeginIt = llvm::scc_begin(
          static_cast<const PartitionsGraph *>(&partitionsGraph));

      auto sccEndIt =
          llvm::scc_end(static_cast<const PartitionsGraph *>(&partitionsGraph));

      for (auto it = sccBeginIt; it != sccEndIt; ++it) {
        SCC partitionsSCC;

        for (auto partitionDescriptor : *it) {
          if (partitionDescriptor != partitionsGraph.getEntryNode()) {
            partitionsSCC.addEquation(partitionsGraph[partitionDescriptor]);
          }
        }

        if (!partitionsSCC.empty()) {
          result.push_back(std::move(partitionsSCC));
        }
      }

      // Create the SCCs for the remaining indices.
      llvm::DenseMap<EquationDescriptor, IndexSet> partitionedEquationIndices;

      for (const Path &path : partitionedCycles) {
        for (const PathDependency &pathDependency : path) {
          partitionedEquationIndices[pathDependency.equation] +=
              pathDependency.equationIndices;
        }
      }

      for (const EquationDescriptor &equation : scc) {
        IndexSet remainingEquationIndices =
            arrayDependencyGraph.getEquation(equation).getIterationRanges();

        remainingEquationIndices -= partitionedEquationIndices[equation];

        if (!remainingEquationIndices.empty()) {
          SCC &remainingIndicesSCC = result.emplace_back();

          remainingIndicesSCC.addEquation(
              EquationView(equation, std::move(remainingEquationIndices)));
        }
      }
    };

    mlir::parallelFor(getContext(), 0, SCCs.size(), processFn);

    llvm::SmallVector<SCC> result;

    for (llvm::SmallVector<SCC> &sccs : sccsPerArraySCC) {
      for (SCC &scc : sccs) {
        result.push_back(std::move(scc));
      }
    }

    return result;
  }

private:
  [[maybe_unused, nodiscard]] bool
  checkEquationsPartitioning(llvm::ArrayRef<Path> cycles) const {
    auto checkEquationFn = [&](EquationDescriptor equation,
                               const IndexSet &indices) {
      for (const Path &path : cycles) {
        for (const PathDependency &pathDependency : path) {
          if (pathDependency.equation == equation) {
            if (pathDependency.equationIndices.overlaps(indices) &&
                pathDependency.equationIndices != indices) {
              return false;
            }
          }
        }
      }

      return true;
    };

    for (const Path &path : cycles) {
      for (const PathDependency &pathDependency : path) {
        if (!checkEquationFn(pathDependency.equation,
                             pathDependency.equationIndices)) {
          return false;
        }
      }
    }

    return true;
  }

  /// Search for the cycles starting from the given equation.
  /// If 'openPaths' is provided, it is populated with the paths whose
  /// traversal has been interrupted because of reaching indices of equations
  /// already belonging to a cycle. Such paths may lead to cycles spanning
  /// multiple of the discovered ones.
  void getEquationsCycles(
      llvm::SmallVectorImpl<Path> &cycles, const WritesMap &writesMap,
      CachedAccesses &cachedWriteAccesses, CachedAccesses &cachedReadAccesses,
      llvm::DenseMap<EquationDescriptor, IndexSet> &visitedEquationIndices,
      EquationDescriptor equation,
      llvm::SmallVectorImpl<Path> *openPaths = nullptr) const {
    // The first equation starts with the full range, as it has no
    // predecessors.
    IndexSet equationIndices(
        arrayDependencyGraph.getEquation(equation).getIterationRanges());

    IndexSet unvisitedEquationIndices =
        equationIndices - visitedEquationIndices[equation];

    if (unvisitedEquationIndices.empty()) {
      return;
    }

    getEquationsCycles(cycles, writesMap, cachedWriteAccesses,
                       cachedReadAccesses, visitedEquationIndices, equation,
                       unvisitedEquationIndices, {}, openPaths);
  }

  void getEquationsCycles(
      llvm::SmallVectorImpl<Path> &cycles, const WritesMap &writesMap,
      CachedAccesses &cachedWriteAccesses, CachedAccesses &cachedReadAccesses,
      llvm::DenseMap<EquationDescriptor, IndexSet> &visitedEquationIndices,
      EquationDescriptor equation, const IndexSet &equationIndices, Path path,
      llvm::SmallVectorImpl<Path> *openPaths) const {
    // Visit all the write accesses. When the indices of the equation get
    // restricted, the written indices may differ and even not overlap anymore.
    // We keep track of the visited indices to avoid going through access
    // functions that would lead to the same cycles.
    IndexSet visitedWrittenIndices;

    for (const Access &currentEquationWriteAccess :
         cachedWriteAccesses[equation]) {
      IndexSet currentEquationWrittenIndices =
          currentEquationWriteAccess.getAccessFunction().map(equationIndices);

      if (visitedWrittenIndices.contains(currentEquationWrittenIndices)) {
        continue;
      }

      visitedWrittenIndices += currentEquationWrittenIndices;

      // The set of read accesses needs to be recomputed according to the
      // current write access being considered. Restricting the set of indices
      // considered for the equation may indeed lead some write accesses to
      // become read accesses. For example, consider the accesses x[i] and
      // x[10 - i], and the original equation indices [0 to 10]. In this case,
      // both the accesses write to the indices [0 to 10] of x. However, if the
      // indices get restricted to [3, 5], they would respectively access
      // x[3 to 5] and x[7 to 5]. When considering the first access as a write
      // access, the second access should be considered as a write access for
      // the equation indices [5 to 5], which lead to x[5], while it should be
      // considered as a read access for the equation indices [3 to 4], which
      // lead to x[7 to 6].

      llvm::SmallVector<Access> currentEquationReadAccesses;

      // The original read accesses remain read accesses. At most, they access
      // to a reduced set of indices, but they will not overlap with written
      // indices.
      llvm::append_range(currentEquationReadAccesses,
                         cachedReadAccesses[equation]);

      // Write accesses, on the contrary, may overlap.
      for (const Access &access : cachedWriteAccesses[equation]) {
        IndexSet accessedVariableIndices =
            access.getAccessFunction().map(equationIndices);

        IndexSet remainingIndices =
            accessedVariableIndices - currentEquationWrittenIndices;

        if (!remainingIndices.empty()) {
          currentEquationReadAccesses.push_back(access);
        }
      }

      for (const Access &readAccess : currentEquationReadAccesses) {
        IndexSet readVariableIndices =
            readAccess.getAccessFunction().map(equationIndices);

        if (readAccess.getVariable() ==
            currentEquationWriteAccess.getVariable()) {
          // Ensure that the written indices are excluded in case of read
          // accesses obtained from write accesses as a consequence of indices
          // restriction.
          readVariableIndices -= currentEquationWrittenIndices;
        }

        auto writingEquationsIt = writesMap.find(readAccess.getVariable());

        if (writingEquationsIt == writesMap.end()) {
          continue;
        }

        for (const MultidimensionalRange &readVariableIndicesRange :
             llvm::make_range(readVariableIndices.rangesBegin(),
                              readVariableIndices.rangesEnd())) {
          writingEquationsIt->second.walkOverlappingObjects(
              readVariableIndicesRange, [&](const WriteInfo &writeInfo) {
                EquationDescriptor writingEquation = writeInfo.getEquation();

                const MultidimensionalRange &writtenVariableIndices =
                    writeInfo.getWrittenVariableIndices();

                // If the ranges do not overlap, then there is no loop involving
                // the writing equation.
                if (!readVariableIndices.overlaps(writtenVariableIndices)) {
                  return;
                }

                // The indices of the read variable that are also written by the
                // identified writing equation.
                auto variableIndicesIntersection =
                    readVariableIndices.intersect(writtenVariableIndices);

                // Determine the indices of the writing equation that lead to
                // the requested access.
                IndexSet writingEquationIndices = getWritingEquationIndices(
                    writingEquation, cachedWriteAccesses[writingEquation],
                    variableIndicesIntersection);

                // Append the current equation to the traversal path.
                PathDependency currentDependency(
                    equation, equationIndices, currentEquationWriteAccess,
                    currentEquationWrittenIndices, readAccess,
                    variableIndicesIntersection);

                // The indices already belonging to a cycle are not visited
                // again, but the path reaching them may still be part of a
                // cycle passing through the already discovered ones.
                if (openPaths) {
                  IndexSet alreadyVisitedIndices =
                      writingEquationIndices.intersect(
                          visitedEquationIndices[writingEquation]);

                  if (!alreadyVisitedIndices.empty()) {
                    addOpenPaths(*openPaths, path, currentDependency,
                                 writingEquation,
                                 cachedWriteAccesses[writingEquation],
                                 alreadyVisitedIndices);
                  }
                }

                // Avoid visiting the same indices multiple times.
                writingEquationIndices -=
                    visitedEquationIndices[writingEquation];

                if (writingEquationIndices.empty()) {
                  return;
                }

                Path extendedPath = path + std::move(currentDependency);

                // Visit the path backwards and restrict the equation indices,
                // if necessary.
                restrictPathIndicesBackward(extendedPath,
                                            extendedPath.size() - 1);

                // Check if the writing equation leads to a cycle.
                if (auto cycle =
                        extractCycleIfAny(extendedPath, writingEquation,
                                          writingEquationIndices)) {
                  for (const PathDependency &pathDependency : *cycle) {
                    visitedEquationIndices[pathDependency.equation] +=
                        pathDependency.equationIndices;
                  }

                  cycles.push_back(std::move(*cycle));
                }

                getEquationsCycles(cycles, writesMap, cachedWriteAccesses,
                                   cachedReadAccesses, visitedEquationIndices,
                                   writingEquation, writingEquationIndices,
                                   std::move(extendedPath), openPaths);
              });
        }
      }
    }
  }

  /// Create the open paths obtained by appending the given dependency and
  /// the writing equation (restricted to the given indices) to a path.
  void addOpenPaths(llvm::SmallVectorImpl<Path> &openPaths, const Path &path,
                    const PathDependency &dependency,
                    EquationDescriptor writingEquation,
                    llvm::ArrayRef<Access> writingEquationWriteAccesses,
                    const IndexSet &writingEquationIndices) const {
    for (const Access &writeAccess : writingEquationWriteAccesses) {
      IndexSet equationIndices = writeAccess.getAccessFunction().inverseMap(
          dependency.readVariableIndices, writingEquationIndices);

      equationIndices = equationIndices.intersect(writingEquationIndices);

      if (equationIndices.empty()) {
        continue;
      }

      IndexSet writtenIndices =
          writeAccess.getAccessFunction().map(equationIndices);

      // Restrict the dependency to the indices reading the ones written by the
      // writing equation.
      PathDependency restrictedDependency(dependency);

      restrictedDependency.readVariableIndices =
          writtenIndices.intersect(dependency.readVariableIndices);

      restrictedDependency.equationIndices =
          dependency.readAccess.getAccessFunction().inverseMap(
              restrictedDependency.readVariableIndices,
              dependency.equationIndices);

      if (restrictedDependency.equationIndices.empty()) {
        continue;
      }

      restrictedDependency.writtenVariableIndices =
          dependency.writeAccess.getAccessFunction().map(
              restrictedDependency.equationIndices);

      // Propagate the restriction to the rest of the path. The backward
      // restriction must start from the restricted dependency, as it stops at
      // the first equation whose indices are not modified.
      Path openPath(path);
      openPath += std::move(restrictedDependency);
      openPath.setClosed(false);
      restrictPathIndicesBackward(openPath, openPath.size() - 1);

      // The last equation has no successor, so its read access is never
      // used to propagate indices. The write access is used as placeholder.
      openPath += PathDependency(writingEquation, equationIndices, writeAccess,
                                 writtenIndices, writeAccess, writtenIndices);

      openPaths.push_back(std::move(openPath));
    }
  }

  /// Compute the indices of an equation that lead to a write to the given
  /// indices of a variable.
  IndexSet getWritingEquationIndices(EquationDescriptor equation,
                                     llvm::ArrayRef<Access> writeAccesses,
                                     const IndexSet &variableIndices) const {
    IndexSet allEquationIndices(
        arrayDependencyGraph.getEquation(equation).getIterationRanges());

    IndexSet writingEquationIndices;

    for (const Access &access : writeAccesses) {
      writingEquationIndices += access.getAccessFunction().inverseMap(
          variableIndices, allEquationIndices);
    }

    return writingEquationIndices;
  }

  void restrictPathIndicesForward(Path &path, size_t startingPoint) const {
    PathDependency *previous = &path[startingPoint];

    for (size_t i = startingPoint + 1, e = path.size(); i < e; ++i) {
      PathDependency *current = &path[i];

      // Propagate the indices read by the previous equation.
      current->writtenVariableIndices = previous->readVariableIndices;

      // Compute the indices of the equation that lead to that write access.
      IndexSet newEquationIndices =
          current->writeAccess.getAccessFunction().inverseMap(
              current->writtenVariableIndices, current->equationIndices);

      if (newEquationIndices == current->equationIndices) {
        // Stop iterating through the path.
        // No further modifications will be performed.
        return;
      }

      current->equationIndices = std::move(newEquationIndices);

      current->readVariableIndices =
          current->readAccess.getAccessFunction().map(current->equationIndices);

      previous = current;
    }
  }

  void restrictPathIndicesBackward(Path &path, size_t startingPoint) const {
    PathDependency *previous = &path[startingPoint];

    for (size_t i = 1, e = startingPoint; i <= e; ++i) {
      PathDependency *current = &path[e - i];

      // Propagate the indices written by the current equation as the indices
      // read by the equation preceding in the path.
      current->readVariableIndices = previous->writtenVariableIndices;

      // Compute the indices of the equation that lead to that read access.
      const Access &readAccess = current->readAccess;

      IndexSet newEquationIndices = readAccess.getAccessFunction().inverseMap(
          current->readVariableIndices, current->equationIndices);

      if (newEquationIndices == current->equationIndices) {
        // Stop iterating through the path.
        // No further modifications will be performed.
        return;
      }

      current->equationIndices = std::move(newEquationIndices);

      current->writtenVariableIndices =
          current->writeAccess.getAccessFunction().map(
              current->equationIndices);

      previous = current;
    }
  }

  std::optional<Path>
  extractCycleIfAny(const Path &path, EquationDescriptor nextEquation,
                    const IndexSet &nextEquationIndices) const {
    if (auto length = path.size(); length <= 1) {
      return std::nullopt;
    }

    // Search along the restricted path if the next equation has
    // already been visited with some of the given indices.
    auto dependencyIt =
        llvm::find_if(path, [&](const PathDependency &dependency) {
          if (dependency.equation != nextEquation) {
            return false;
          }

          return dependency.equationIndices.overlaps(nextEquationIndices);
        });

    if (dependencyIt != path.end()) {
      // Check if the path involves more than one array equation.
      bool isSelfLoop = std::all_of(
          dependencyIt, path.end(), [&](const PathDependency &dependency) {
            return dependency.equation == path.begin()->equation;
          });

      if (!isSelfLoop) {
        Path cycle;

        for (auto it = dependencyIt; it != path.end(); ++it) {
          cycle = cycle + std::move(*it);
        }

        return cycle;
      }
    }

    return std::nullopt;
  }

  /// Decompose the given paths into the edges connecting their consecutive
  /// equations. Each edge is returned as an open path with two elements, and
  /// duplicate edges are discarded.
  llvm::SmallVector<Path, 3> getUniqueEdges(llvm::ArrayRef<Path> paths) const {
    llvm::SmallVector<Path, 3> edges;

    llvm::DenseMap<std::pair<EquationView, EquationView>,
                   llvm::SmallVector<size_t, 1>>
        edgesMap;

    auto isSameAccess = [](const Access &first, const Access &second) {
      return first.getVariable() == second.getVariable() &&
             first.getAccessFunction() == second.getAccessFunction();
    };

    for (const Path &path : paths) {
      for (size_t i = 1, e = path.size(); i < e; ++i) {
        const PathDependency &source = path[i - 1];
        const PathDependency &destination = path[i];

        auto &candidates = edgesMap[std::make_pair(
            EquationView(source.equation, source.equationIndices),
            EquationView(destination.equation, destination.equationIndices))];

        bool isDuplicate = llvm::any_of(candidates, [&](size_t edgeIndex) {
          const Path &edge = edges[edgeIndex];

          return isSameAccess(edge[0].readAccess, source.readAccess) &&
                 isSameAccess(edge[1].writeAccess, destination.writeAccess);
        });

        if (isDuplicate) {
          continue;
        }

        Path edge;
        edge.setClosed(false);
        edge += source;
        edge += destination;

        candidates.push_back(edges.size());
        edges.push_back(std::move(edge));
      }
    }

    return edges;
  }

  /// Add the positions of a path to the index of the paths containing each
  /// equation.
  void indexPath(PathsByEquation &index, const Path &path,
                 size_t position) const {
    llvm::SmallVector<EquationDescriptor, 3> equations;

    for (const PathDependency &pathDependency : path) {
      if (!llvm::is_contained(equations, pathDependency.equation)) {
        equations.push_back(pathDependency.equation);
        index[pathDependency.equation].push_back(position);
      }
    }
  }

  /// Check if splitting a path according to the equations of another one
  /// would lead to a modification.
  bool needsSplit(const Path &path, const Path &other) const {
    for (const PathDependency &pathDependency : path) {
      for (const PathDependency &otherDependency : other) {
        if (pathDependency.equation == otherDependency.equation &&
            pathDependency.equationIndices.overlaps(
                otherDependency.equationIndices) &&
            !otherDependency.equationIndices.contains(
                pathDependency.equationIndices)) {
          return true;
        }
      }
    }

    return false;
  }

  /// Check if splitting the given cycles according to the indices of an
  /// equation would lead to a modification.
  bool wouldSplit(llvm::ArrayRef<Path> cycles, EquationDescriptor equation,
                  const IndexSet &equationIndices) const {
    for (const Path &cycle : cycles) {
      for (const PathDependency &pathDependency : cycle) {
        if (pathDependency.equation == equation &&
            pathDependency.equationIndices.overlaps(equationIndices) &&
            !equationIndices.contains(pathDependency.equationIndices)) {
          return true;
        }
      }
    }

    return false;
  }

  /// Add a cycle to the given list, after having split the existing cycles
  /// and the new one so that each of their equations either exactly match or
  /// do not overlap.
  /// The index of the cycles containing each equation is used to restrict the
  /// splitting to the cycles involving the equations of the new one. The
  /// order of the cycles is preserved.
  void addCycleAndSplit(llvm::SmallVectorImpl<Path> &cycles,
                        PathsByEquation &index, Path newCycle) const {
    llvm::SmallVector<EquationDescriptor, 3> newCycleEquations;

    for (const PathDependency &pathDependency : newCycle) {
      if (!llvm::is_contained(newCycleEquations, pathDependency.equation)) {
        newCycleEquations.push_back(pathDependency.equation);
      }
    }

    auto getCandidates = [&]() {
      llvm::SmallVector<size_t> candidates;

      for (EquationDescriptor equation : newCycleEquations) {
        if (auto it = index.find(equation); it != index.end()) {
          llvm::append_range(candidates, it->getSecond());
        }
      }

      llvm::sort(candidates);
      candidates.erase(llvm::unique(candidates), candidates.end());
      return candidates;
    };

    // Split the existing cycles.
    llvm::DenseMap<size_t, llvm::SmallVector<Path, 3>> splitCycles;

    for (size_t candidate : getCandidates()) {
      if (!needsSplit(cycles[candidate], newCycle)) {
        continue;
      }

      llvm::SmallVector<Path, 3> pieces;
      pieces.push_back(std::move(cycles[candidate]));

      for (const PathDependency &pathDependency : newCycle) {
        llvm::SmallVector<Path, 3> split;

        for (Path &piece : pieces) {
          splitCycle(split, std::move(piece), pathDependency.equation,
                     pathDependency.equationIndices);
        }

        pieces = std::move(split);
      }

      splitCycles[candidate] = std::move(pieces);
    }

    if (!splitCycles.empty()) {
      // Replace the split cycles with their pieces, keeping the order.
      llvm::SmallVector<Path, 3> newCycles;

      for (size_t i = 0, e = cycles.size(); i < e; ++i) {
        if (auto it = splitCycles.find(i); it != splitCycles.end()) {
          for (Path &piece : it->getSecond()) {
            newCycles.push_back(std::move(piece));
          }
        } else {
          newCycles.push_back(std::move(cycles[i]));
        }
      }

      cycles = std::move(newCycles);
      index.clear();

      for (size_t i = 0, e = cycles.size(); i < e; ++i) {
        indexPath(index, cycles[i], i);
      }
    }

    // Split the new cycle. Splitting according to an equation not belonging
    // to the new cycle, or multiple times according to the same indices of an
    // equation, has no effect.
    llvm::SmallVector<Path, 3> newCycles;
    newCycles.push_back(std::move(newCycle));
    llvm::DenseSet<EquationView> splitViews;

    for (size_t candidate : getCandidates()) {
      for (const PathDependency &pathDependency : cycles[candidate]) {
        if (!llvm::is_contained(newCycleEquations, pathDependency.equation)) {
          continue;
        }

        // Skip the indices that would not lead to a split.
        if (!wouldSplit(newCycles, pathDependency.equation,
                        pathDependency.equationIndices)) {
          continue;
        }

        if (!splitViews
                 .insert(EquationView(pathDependency.equation,
                                      pathDependency.equationIndices))
                 .second) {
          continue;
        }

        llvm::SmallVector<Path, 3> split;

        for (Path &currentNewCycle : newCycles) {
          splitCycle(split, std::move(currentNewCycle), pathDependency.equation,
                     pathDependency.equationIndices);
        }

        newCycles = std::move(split);
      }
    }

    for (Path &cycle : newCycles) {
      indexPath(index, cycle, cycles.size());
      cycles.push_back(std::move(cycle));
    }
  }

  /// Split a cycle so that its components either exactly match or do not
  /// overlap the given equation.
  void splitCycle(llvm::SmallVectorImpl<Path> &result, Path cycle,
                  EquationDescriptor equation,
                  const IndexSet &equationIndices) const {
    llvm::SmallVector<Path, 3> workList;
    workList.push_back(std::move(cycle));

    auto findOverlappingPos = [&](const Path &path) -> std::optional<size_t> {
      for (const auto &pathDependency : llvm::enumerate(path)) {
        if (pathDependency.value().equation == equation &&
            pathDependency.value().equationIndices.overlaps(equationIndices) &&
            !equationIndices.contains(pathDependency.value().equationIndices)) {
          return pathDependency.index();
        }
      }

      return std::nullopt;
    };

    while (!workList.empty()) {
      Path currentCycle = workList.pop_back_val();

      // Search for an equation that has overlapping but fully contained
      // indices.
      std::optional<size_t> overlappingPos = findOverlappingPos(currentCycle);

      if (!overlappingPos) {
        // No need for a split.
        result.push_back(std::move(currentCycle));
        continue;
      }

      const PathDependency &node = currentCycle[*overlappingPos];
      IndexSet commonIndices = node.equationIndices.intersect(equationIndices);
      IndexSet difference = node.equationIndices - commonIndices;

      // Copy the original cycle and set the indices obtained as difference.
      Path differenceCycle(currentCycle);
      setEquationIndices(differenceCycle[*overlappingPos], difference);
      restrictPathIndicesForward(differenceCycle, *overlappingPos);
      restrictPathIndicesBackward(differenceCycle, *overlappingPos);
      workList.push_back(std::move(differenceCycle));

      // Create the cycle with the common indices. Reuse the original instance
      // to reduce the copy overhead.
      setEquationIndices(currentCycle[*overlappingPos], commonIndices);
      restrictPathIndicesForward(currentCycle, *overlappingPos);
      restrictPathIndicesBackward(currentCycle, *overlappingPos);
      workList.push_back(std::move(currentCycle));
    }
  }

  void setEquationIndices(PathDependency &node, const IndexSet &indices) const {
    node.equationIndices = indices;
    node.writtenVariableIndices =
        node.writeAccess.getAccessFunction().map(indices);
    node.readVariableIndices = node.readAccess.getAccessFunction().map(indices);
  }
};
} // namespace marco::modeling

#endif // MARCO_MODELING_CYCLES_H
