#ifndef MARCO_MODELING_ARRAYEQUATIONSDEPENDENCYGRAPH_H
#define MARCO_MODELING_ARRAYEQUATIONSDEPENDENCYGRAPH_H

#include "marco/Modeling/Dependency.h"
#include "marco/Modeling/SCC.h"
#include "marco/Modeling/SingleEntryDigraph.h"
#include "marco/Modeling/SingleEntryWeaklyConnectedDigraph.h"
#include "mlir/IR/Threading.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SCCIterator.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <type_traits>

namespace marco::modeling {
/// Graph storing the dependencies between array equations.
/// An edge from equation A to equation B is created if the computations inside
/// A depends on B, meaning that B needs to be computed first. The order of
/// computations is therefore given by a post-order visit of the graph.
template <typename VariableProperty, typename EquationProperty,
          typename Graph =
              internal::dependency::SingleEntryWeaklyConnectedDigraph<
                  internal::dependency::ArrayEquation<EquationProperty>>>
class ArrayEquationsDependencyGraph {
public:
  using Base = Graph;

  using Variable = internal::dependency::ArrayVariable<VariableProperty>;
  using VariableId = typename Variable::Id;
  using Equation = typename Graph::VertexProperty;

  using EquationDescriptor = typename Graph::VertexDescriptor;
  using AccessProperty = typename Equation::Access::Property;

  using Access =
      ::marco::modeling::dependency::Access<VariableProperty, AccessProperty>;

  using WriteInfo =
      internal::dependency::WriteInfo<Graph, VariableId, EquationDescriptor>;

  using WritesMap = llvm::DenseMap<VariableId, RTree<WriteInfo>>;
  using SCC = internal::dependency::SCC<Graph>;

private:
  mlir::MLIRContext *context;
  std::shared_ptr<Graph> graph;
  WritesMap writesMap;

public:
  template <
      typename G = Graph,
      typename = typename std::enable_if<std::is_same_v<
          G, internal::dependency::SingleEntryWeaklyConnectedDigraph<
                 typename G::VertexProperty, typename G::EdgeProperty>>>::type>
  explicit ArrayEquationsDependencyGraph(mlir::MLIRContext *context)
      : context(context) {
    graph = std::make_shared<Graph>();
  }

  ArrayEquationsDependencyGraph(mlir::MLIRContext *context,
                                std::shared_ptr<Graph> graph)
      : context(context), graph(graph) {
    mapWrites();
    addEdges(graph->verticesBegin(), graph->verticesEnd());
  }

  [[nodiscard]] mlir::MLIRContext *getContext() const {
    assert(context != nullptr);
    return context;
  }

  /// @name Forwarded methods
  /// {

  Equation &getEquation(EquationDescriptor descriptor) {
    return (*graph)[descriptor];
  }

  const Equation &getEquation(EquationDescriptor descriptor) const {
    return (*graph)[descriptor];
  }

  EquationProperty &operator[](EquationDescriptor descriptor) {
    return getEquation(descriptor).getProperty();
  }

  const EquationProperty &operator[](EquationDescriptor descriptor) const {
    return getEquation(descriptor).getProperty();
  }

  auto equationsBegin() const { return graph->verticesBegin(); }

  auto equationsEnd() const { return graph->verticesEnd(); }

  /// }

  void addEquations(llvm::ArrayRef<EquationProperty> equations) {
    // Add the equations to the graph and determine which equation writes
    // into which variable, together with the accessed indices.
    std::vector<EquationDescriptor> vertices =
        addEquationsAndMapWrites(equations);

    // Add the edges.
    addEdges(vertices.begin(), vertices.end());
  }

  /// Get all the SCCs.
  std::vector<SCC> getSCCs() const {
    std::vector<SCC> result;

    for (auto scc = llvm::scc_begin(&static_cast<const Graph &>(*graph)),
              end = llvm::scc_end(&static_cast<const Graph &>(*graph));
         scc != end; ++scc) {
      std::vector<EquationDescriptor> equations;

      for (const auto &equation : *scc) {
        equations.push_back(equation);
      }

      // Ignore the entry node
      if (equations.size() > 1 || equations[0] != graph->getEntryNode()) {
        result.emplace_back(*graph, equations.begin(), equations.end());
      }
    }

    return result;
  }

  /// Get the writes map of all the equations added to the graph.
  const WritesMap &getWritesMap() const { return writesMap; }

  /// Map each array variable to the equations that write into some of its
  /// scalar positions.
  ///
  /// @param equationsBegin  beginning of the equations list
  /// @param equationsEnd    ending of the equations list
  /// @return variable - equations map
  template <typename It>
  WritesMap getWritesMap(It equationsBegin, It equationsEnd) const {
    WritesMap result;

    for (It it = equationsBegin; it != equationsEnd; ++it) {
      const auto &equation = (*graph)[*it];
      std::vector<Access> writeAccesses = equation.getWrites();
      IndexSet writtenIndices;

      if (!writeAccesses.empty()) {
        for (const auto &writeAccess : writeAccesses) {
          const auto &accessFunction = writeAccess.getAccessFunction();
          writtenIndices += accessFunction.map(equation.getIterationRanges());
        }

        for (const MultidimensionalRange &writtenIndicesRange :
             llvm::make_range(writtenIndices.rangesBegin(),
                              writtenIndices.rangesEnd())) {
          result[writeAccesses[0].getVariable()].insert(
              WriteInfo(*graph, writeAccesses[0].getVariable(),
                        writtenIndicesRange, *it));
        }
      }
    }

    return result;
  }

private:
  std::vector<EquationDescriptor>
  addEquationsAndMapWrites(llvm::ArrayRef<EquationProperty> equations) {
    std::vector<EquationDescriptor> vertices;

    // Add the vertices sequentially, so that their order (and thus the order
    // of the graph visits) only depends on the order of the equations.
    for (const EquationProperty &equationProperty : equations) {
      vertices.push_back(graph->addVertex(Equation(equationProperty)));
    }

    mapWrites(vertices);
    return vertices;
  }

  void mapWrites() {
    llvm::SmallVector<EquationDescriptor> vertices(equationsBegin(),
                                                   equationsEnd());

    mapWrites(vertices);
  }

  /// Map the writes of the given equations.
  /// The written indices are computed in parallel, while the writes map is
  /// populated sequentially according to the order of the equations.
  void mapWrites(llvm::ArrayRef<EquationDescriptor> vertices) {
    llvm::SmallVector<std::optional<std::pair<VariableId, IndexSet>>>
        writtenIndices(vertices.size());

    mlir::parallelFor(getContext(), 0, vertices.size(), [&](size_t i) {
      writtenIndices[i] = getWrittenIndices((*graph)[vertices[i]]);
    });

    for (size_t i = 0, e = vertices.size(); i < e; ++i) {
      if (!writtenIndices[i]) {
        continue;
      }

      const auto &[variableId, indices] = *writtenIndices[i];

      for (const MultidimensionalRange &writtenIndicesRange :
           llvm::make_range(indices.rangesBegin(), indices.rangesEnd())) {
        writesMap[variableId].insert(
            WriteInfo(*graph, variableId, writtenIndicesRange, vertices[i]));
      }
    }
  }

  /// Get the variable written by an equation, together with the written
  /// indices.
  std::optional<std::pair<VariableId, IndexSet>>
  getWrittenIndices(const Equation &equation) const {
    std::vector<Access> writeAccesses = equation.getWrites();

    if (writeAccesses.empty()) {
      return std::nullopt;
    }

    IndexSet writtenIndices;

    for (const Access &writeAccess : writeAccesses) {
      const auto &accessFunction = writeAccess.getAccessFunction();
      writtenIndices += accessFunction.map(equation.getIterationRanges());
    }

    return std::make_pair(writeAccesses[0].getVariable(),
                          std::move(writtenIndices));
  }

  /// Explore the read accesses in order to determine the dependencies among the
  /// equations. An equation e1 depends on another equation e2 if e1 reads (a
  /// part) of a variable that is written by e2. In this case, an arc from e1
  /// to e2 is inserted (meaning that e1 needs the result of e2).
  /// The dependencies are computed in parallel, while the edges are added
  /// sequentially according to the order of the equations.
  template <typename EquationsIt>
  void addEdges(EquationsIt equationsBeginIt, EquationsIt equationsEndIt) {
    llvm::SmallVector<EquationDescriptor> sources(equationsBeginIt,
                                                  equationsEndIt);

    llvm::SmallVector<llvm::SmallVector<EquationDescriptor>> destinations(
        sources.size());

    mlir::parallelFor(getContext(), 0, sources.size(), [&](size_t i) {
      const Equation &equation = (*graph)[sources[i]];
      std::vector<Access> reads = equation.getReads();
      llvm::MapVector<VariableId, IndexSet> readVariables;

      // First collect the read indices, so that only one edge can be later
      // created in case of multiple accesses to the same variable.
      for (const Access &read : reads) {
        IndexSet readIndices =
            read.getAccessFunction().map(equation.getIterationRanges());

        readVariables[read.getVariable()] += readIndices;
      }

      // Collect the destinations of the edges.
      for (const auto &readEntry : readVariables) {
        const VariableId &variableId = readEntry.first;
        const IndexSet &readIndices = readEntry.second;
        auto writeInfosIt = writesMap.find(variableId);

        if (writeInfosIt == writesMap.end()) {
          continue;
        }

        for (const auto &readIndicesRange : llvm::make_range(
                 readIndices.rangesBegin(), readIndices.rangesEnd())) {
          writeInfosIt->second.walkOverlappingObjects(
              readIndicesRange, [&](const WriteInfo &writeInfo) {
                const MultidimensionalRange &writtenIndices =
                    writeInfo.getWrittenVariableIndices();

                if (readIndices.overlaps(writtenIndices)) {
                  destinations[i].push_back(writeInfo.getEquation());
                }
              });
        }
      }
    });

    // Create the edges.
    for (size_t i = 0, e = sources.size(); i < e; ++i) {
      for (EquationDescriptor destination : destinations[i]) {
        graph->addEdge(sources[i], destination);
      }
    }
  }
};
} // namespace marco::modeling

#endif // MARCO_MODELING_ARRAYEQUATIONSDEPENDENCYGRAPH_H
