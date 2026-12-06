String configName = "debian-12"
String dockerfile = "debian-12.Dockerfile"

node {
    agent {
        label 'x86_64-linux'
    }

    String localWorkspace = "${WORKSPACE}/" + configName

    String srcPath = localWorkspace + "/src"
    String buildPath = localWorkspace + "/build"
    String installPath = localWorkspace + "/install"

    String marcoSrcPath = srcPath + "/marco"
    String marcoBuildPath = buildPath + "/marco"
    String marcoInstallPath = installPath + "/marco"

    stage("Checkout") {
        dir(marcoSrcPath) {
            def scmVars = checkout(scm)
            env.GIT_COMMIT = scmVars.GIT_COMMIT
            env.LLVM_COMMIT = sh(script: "git rev-parse HEAD:deps/llvm-project", returnStdout: true).trim()
            env.MARCO_RUNTIME_COMMIT = sh(script: "git rev-parse HEAD:deps/marco-runtime", returnStdout: true).trim()
        }
    }

    String dockerMARCOImageName = 'marco-compiler/marco-package-' + configName

    String dockerArgs =
        " --secret type=env,id=LLVM_PARALLEL_COMPILE_JOBS" +
        " --secret type=env,id=LLVM_PARALLEL_LINK_JOBS" +
        " --build-arg LLVM_COMMIT=" + env.LLVM_COMMIT +
        " --build-arg MARCO_RUNTIME_COMMIT=" + env.MARCO_RUNTIME_COMMIT +
        " --build-arg LLVM_BUILD_TYPE=Release" +
        " --build-arg LLVM_ENABLE_ASSERTIONS=OFF" +
        " --build-arg LLVM_BUILD_LLVM_DYLIB=OFF" +
        " --build-arg LLVM_LINK_LLVM_DYLIB=OFF" +
        " --build-arg MARCO_RUNTIME_BUILD_TYPE=Release" +
        " -f " + marcoSrcPath + "/.jenkins/" + dockerfile +
        " " + marcoSrcPath + "/.jenkins";

    stage('Docker image') {
        withEnv([
            "DOCKER_BUILDKIT=1",
            "LLVM_PARALLEL_COMPILE_JOBS=${env.LLVM_PARALLEL_COMPILE_JOBS ?: '1'}",
            "LLVM_PARALLEL_LINK_JOBS=${env.LLVM_PARALLEL_LINK_JOBS ?: '1'}"
        ]) {
            dockerImage = docker.build(dockerMARCOImageName + ":" + env.GIT_COMMIT[0..6], dockerArgs)
        }
    }

    dockerImage.inside() {
        stage("OS information") {
            sh "cat /etc/os-release"
        }

        stage('Configure') {
            cmake arguments: "-S " + marcoSrcPath + " -B " + marcoBuildPath + " -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_LINKER_TYPE=MOLD -DCMAKE_INSTALL_PREFIX=" + marcoInstallPath + " -DPython3_EXECUTABLE=/virtualenv/bin/python", installation: 'InSearchPath', label: 'Configure'
        }

        stage('Install') {
            cmake arguments: "--build " + marcoBuildPath + " --target install", installation: 'InSearchPath', label: 'Install'
        }

        stage('Package') {
            sh "chmod +x " + marcoSrcPath + "/.jenkins/package/" + configName + "/build.sh"
            sh marcoSrcPath + "/.jenkins/package/" + configName + "/build.sh " + marcoSrcPath + " " + marcoInstallPath

            sshPublisher(publishers: [sshPublisherDesc(configName: 'marco-package', transfers: [sshTransfer(cleanRemote: false, excludes: '', execCommand: '', execTimeout: 120000, flatten: false, makeEmptyDirs: false, noDefaultExcludes: false, patternSeparator: '[, ]+', remoteDirectory: configName + "/amd64", remoteDirectorySDF: false, sourceFiles: '*.deb')], usePromotionTimestamp: false, useWorkspaceInPromotion: false, verbose: false)])
        }
    }
}
