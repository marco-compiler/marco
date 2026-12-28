#ifndef MARCO_FRONTEND_FRONTENDACTIONS_H
#define MARCO_FRONTEND_FRONTENDACTIONS_H

#include "marco/AST/BaseModelica/AST.h"
#include "marco/AST/Modelica/AST.h"
#include "marco/Frontend/DiagnosticHandler.h"
#include "marco/Frontend/FrontendAction.h"
#include "marco/IO/InputFile.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "clang/CodeGen/BackendUtil.h"
#include "llvm/Target/TargetMachine.h"

namespace marco::frontend {
//===---------------------------------------------------------------------===//
// Custom actions
//===---------------------------------------------------------------------===//

class InitOnlyAction : public FrontendAction {
public:
  void executeAction() override;

private:
  void printCategory(llvm::raw_ostream &os, llvm::StringRef category) const;

  void printOption(llvm::raw_ostream &os, llvm::StringRef name,
                   llvm::StringRef value);

  void printOption(llvm::raw_ostream &os, llvm::StringRef name, bool value);

  void printOption(llvm::raw_ostream &os, llvm::StringRef name, long value);

  void printOption(llvm::raw_ostream &os, llvm::StringRef name, double value);
};

//===---------------------------------------------------------------------===//
// AST actions
//===---------------------------------------------------------------------===//

enum class ASTActionKind { Parse };

class ASTAction : public FrontendAction {
protected:
  explicit ASTAction(ASTActionKind action);

public:
  bool beginSourceFilesAction() override;

private:
  /// Parse a Modelica file. Its AST is placed after the ones of the files
  /// defining its enclosing packages.
  bool parseModelica(const io::InputFile &input);

  /// Parse the Base Modelica file, of which there can be at most one,
  /// removing the top-level package enclosing its classes.
  bool parseBaseModelica(const io::InputFile &input);

  /// Load a source file, keeping its buffer alive. Returns a null pointer if
  /// the file can't be read.
  std::shared_ptr<SourceFile> loadSourceFile(const io::InputFile &input);

  /// Parse a Modelica file. Returns a null pointer in case of error.
  std::unique_ptr<ast::modelica::StoredDefinition>
  parseStoredDefinition(const io::InputFile &input);

protected:
  /// Parse a file of a library, keeping its AST alive. Returns a null pointer
  /// in case of error.
  const ast::modelica::StoredDefinition *loadLibraryFile(llvm::StringRef file);

private:
  ASTActionKind action;

  /// The buffers of the source files, which must outlive the ASTs.
  llvm::SmallVector<std::unique_ptr<llvm::MemoryBuffer>> sourceBuffers;

protected:
  /// The ASTs of the Modelica source files. The files with a within-clause
  /// follow the ones defining the enclosing packages.
  llvm::SmallVector<std::unique_ptr<ast::modelica::StoredDefinition>>
      modelicaASTs;

  /// The ASTs of the files loaded from the libraries.
  llvm::SmallVector<std::unique_ptr<ast::modelica::StoredDefinition>>
      libraryASTs;

  /// The AST of the Base Modelica source file, if any.
  std::unique_ptr<ast::bmodelica::Root> baseModelicaAST;
};

class EmitASTAction : public ASTAction {
public:
  EmitASTAction();

  void executeAction() override;
};

//===---------------------------------------------------------------------===//
// CodeGen actions
//===---------------------------------------------------------------------===//

enum class CodeGenActionKind {
  GenerateMLIRModelica,
  GenerateMLIRBaseModelica,
  GenerateMLIRLLVM,
  GenerateLLVMIR
};

class CodeGenAction : public ASTAction {
protected:
  explicit CodeGenAction(CodeGenActionKind action);

public:
  ~CodeGenAction() override;

  bool beginSourceFilesAction() override;

protected:
  /// Set up the LLVM's TargetMachine.
  bool setUpTargetMachine();

  /// Get the LLVM's TargetMachine.
  llvm::TargetMachine &getTargetMachine();

  /// Get the LLVM's TargetMachine.
  const llvm::TargetMachine &getTargetMachine() const;

  /// Get the data layout of the machine for which the code is being
  /// compiled.
  llvm::DataLayout getDataLayout() const;

  /// @name MLIR
  /// {

  /// Register the MLIR dialects that can be encountered while parsing.
  void registerMLIRDialects();

  /// Register the MLIR extensions.
  void registerMLIRExtensions();

  /// Create the MLIR context.
  void createMLIRContext();

  /// Get the MLIR context.
  mlir::MLIRContext &getMLIRContext();

  /// Create the LLVM context.
  void createLLVMContext();

  /// Get the LLVM context.
  llvm::LLVMContext &getLLVMContext();

  /// Parse MLIR from the source file if in MLIR format, or generate it
  /// according to the source file type. Modelica classes are lowered to the
  /// Modelica dialect, without flattening the model.
  bool generateMLIR();

  /// Parse MLIR from the source file if in MLIR format (or generate it)
  /// and obtain the Modelica dialect. Base Modelica sources are lowered
  /// directly to the Base Modelica dialect.
  bool generateMLIRModelica();

  /// Parse MLIR from the source file if in MLIR format (or generate it)
  /// and obtain the Base Modelica dialect.
  bool generateMLIRBaseModelica();

  /// Build the pipeline leading to a module in Base Modelica with a single
  /// model. Modelica and Base Modelica classes can be mixed.
  void buildMLIRBaseModelicaGenerationPipeline(mlir::PassManager &pm);

  /// Set the target triple and the data layout inside the MLIR module, and
  /// verify it.
  bool finalizeMLIRModule();

  /// Parse MLIR from the source file if in MLIR format (or generate it)
  /// and obtain the LLVM dialect.
  bool generateMLIRLLVM();

  /// Set the target triple inside the MLIR module.
  void setMLIRModuleTargetTriple();

  /// Set the data layout inside the MLIR module.
  void setMLIRModuleDataLayout();

  mlir::DataLayoutSpecInterface buildBaseModelicaDataLayoutSpec();

  /// }
  /// @name Pipelines.
  /// {

  /// Set up the pass manager according to the frontend options.
  void configureMLIRPassManager(mlir::PassManager &pm);

  /// Build the pipeline used to flatten the model, starting from the classes
  /// in the Modelica dialect.
  void buildMLIRFlatteningPipeline(mlir::PassManager &pm);

  /// Build the pipeline used to bring the model into a canonical form.
  void buildMLIRModelCanonicalizationPipeline(mlir::PassManager &pm);

  /// Build the pipeline used to solve the model.
  void buildMLIRModelSolvingPipeline(mlir::PassManager &pm);

  /// Build the pipeline used to lower the various dialects to LLVM dialect.
  void buildMLIRLoweringPipeline(mlir::PassManager &pm);

  /// }
  /// @name Modelica passes.
  /// {

  std::unique_ptr<mlir::Pass> createMLIRInstantiationPass();

  std::unique_ptr<mlir::Pass> createMLIRSimplificationPass();

  std::unique_ptr<mlir::Pass> createMLIRReadOnlyVariablesPropagationPass();

  std::unique_ptr<mlir::Pass> createMLIRMatchingPass();

  std::unique_ptr<mlir::Pass> createMLIRFunctionScalarizationPass();

  std::unique_ptr<mlir::Pass> createMLIRRungeKuttaPass(llvm::StringRef variant);
  std::unique_ptr<mlir::Pass> createMLIREulerForwardPass();
  std::unique_ptr<mlir::Pass> createMLIRIDAPass();

  std::unique_ptr<mlir::Pass> createMLIRSCCSolvingBySubstitutionPass();
  std::unique_ptr<mlir::Pass> createMLIRSCCSolvingWithKINSOLPass();

  /// }
  /// @name Conversion passes.
  /// {

  std::unique_ptr<mlir::Pass> createMLIRBaseModelicaToRuntimeConversionPass();

  std::unique_ptr<mlir::Pass>
  createMLIRBaseModelicaExternalCallsConversionPass();

  /// }
  /// @name MLIR built-in passes.
  /// {

  std::unique_ptr<mlir::Pass> createMLIROneShotBufferizePass();
  void buildMLIRBufferDeallocationPipeline(mlir::OpPassManager &pm);
  void addMLIRLoopTilingPass(mlir::OpPassManager &pm);
  std::unique_ptr<mlir::Pass> createMLIRPromoteBuffersToStackPass();

  /// }
  /// @name LLVM-IR
  /// {

  /// Register the translations needed to emit LLVM-IR.
  void registerMLIRToLLVMIRTranslations();

  /// Parse LLVM-IR from the source file if in LLVM-IR format, or generate
  /// it according to the source file type.
  bool generateLLVMIR();

  /// Set the target triple inside the LLVM module.
  void setLLVMModuleTargetTriple();

  /// Set the data layout inside the LLVM module.
  void setLLVMModuleDataLayout();

  /// Run the optimization (aka middle-end) pipeline on the LLVM module
  /// associated with this action. If an LLVM-IR output is requested, then the
  /// module is also written to the given stream.
  void runLLVMIRPipeline(clang::BackendAction backendAction,
                         std::unique_ptr<llvm::raw_pwrite_stream> &os);

  /// }
  /// @name Backend
  /// {

  void emitBackendOutput(clang::BackendAction backendAction,
                         llvm::raw_pwrite_stream &os);

  /// }

private:
  CodeGenActionKind action;
  std::unique_ptr<llvm::TargetMachine> targetMachine;
  mlir::DialectRegistry mlirDialectRegistry;
  std::unique_ptr<mlir::MLIRContext> mlirContext;
  std::unique_ptr<DiagnosticHandler> diagnosticHandler;
  std::unique_ptr<llvm::LLVMContext> llvmContext;

protected:
  std::unique_ptr<mlir::ModuleOp> mlirModule;
  std::unique_ptr<llvm::Module> llvmModule;
};

class EmitMLIRModelicaAction : public CodeGenAction {
public:
  EmitMLIRModelicaAction();

  void executeAction() override;
};

class EmitMLIRBaseModelicaAction : public CodeGenAction {
public:
  EmitMLIRBaseModelicaAction();

  void executeAction() override;
};

class EmitMLIRLLVMAction : public CodeGenAction {
public:
  EmitMLIRLLVMAction();

  void executeAction() override;
};

class EmitLLVMIRAction : public CodeGenAction {
public:
  EmitLLVMIRAction();

  void executeAction() override;
};

class EmitBitcodeAction : public CodeGenAction {
public:
  EmitBitcodeAction();

  void executeAction() override;
};

class EmitAssemblyAction : public CodeGenAction {
public:
  EmitAssemblyAction();

  void executeAction() override;
};

class EmitObjAction : public CodeGenAction {
public:
  EmitObjAction();

  void executeAction() override;
};
} // namespace marco::frontend

#endif // MARCO_FRONTEND_FRONTENDACTIONS_H
