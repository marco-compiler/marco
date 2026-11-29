#include "marco/Frontend/DiagnosticHandler.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Frontend/CompilerInstance.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace ::marco::frontend;

namespace marco::frontend {
DiagnosticHandler::DiagnosticHandler(CompilerInstance &instance)
    : instance(&instance) {}

mlir::LogicalResult DiagnosticHandler::emit(mlir::DiagnosticSeverity severity,
                                            mlir::Location loc,
                                            llvm::StringRef message,
                                            llvm::ArrayRef<std::string> notes) {
  if (mlir::failed(emit(severity, loc, message))) {
    return mlir::failure();
  }

  for (const auto &note : notes) {
    if (mlir::failed(emit(mlir::DiagnosticSeverity::Note, loc, note))) {
      return mlir::failure();
    }
  }

  return mlir::success();
}

mlir::LogicalResult DiagnosticHandler::emit(mlir::DiagnosticSeverity severity,
                                            mlir::Location loc,
                                            llvm::StringRef message) {
  // Determine the clang-equivalent severity.
  clang::DiagnosticsEngine::Level level;

  if (severity == mlir::DiagnosticSeverity::Error) {
    level = clang::DiagnosticsEngine::Error;
  } else if (severity == mlir::DiagnosticSeverity::Warning) {
    level = clang::DiagnosticsEngine::Level::Warning;
  } else if (severity == mlir::DiagnosticSeverity::Note) {
    level = clang::DiagnosticsEngine::Level::Note;
  } else if (severity == mlir::DiagnosticSeverity::Remark) {
    level = clang::DiagnosticsEngine::Level::Remark;
  } else {
    return mlir::failure();
  }

  // The diagnostics must never be declined, as MLIR would print them without
  // counting the errors, which determine the exit code.
  auto &diags = instance->getDiagnostics();
  clang::SourceLocation clangLoc;
  std::string prefix;

  if (auto fileLoc = loc->findInstanceOf<mlir::FileLineColLoc>()) {
    llvm::StringRef fileName = fileLoc.getFilename().getValue();
    unsigned line = fileLoc.getLine();
    unsigned column = fileLoc.getColumn();

    // Convert the MLIR location to a Clang location. Clang requires lines and
    // columns to start from 1.
    if (line != 0 && column != 0) {
      auto &sourceManager = instance->getSourceManager();
      auto fileRef = sourceManager.getFileManager().getFileRef(fileName);

      if (fileRef) {
        clangLoc = sourceManager.translateFileLineCol(*fileRef, line, column);
      } else {
        llvm::consumeError(fileRef.takeError());
      }

      // The position is still reported if the file is not available.
      if (clangLoc.isInvalid()) {
        prefix = llvm::formatv("{0}:{1}:{2}: ", fileName, line, column).str();
      }
    }
  }

  diags.Report(clangLoc, diags.getCustomDiagID(level, "%0"))
      << prefix + message.str();

  return mlir::success();
}
} // namespace marco::frontend
