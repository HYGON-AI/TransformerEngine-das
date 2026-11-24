#!/bin/bash
source /opt/dtk/env.sh
# wheel 只构建了 pytorch 扩展, 但 transformer_engine 里自带 jax 子包, 不设置
# NVTE_FRAMEWORK 时每个进程 import 都会打印 "Detected a Jax installation..." 的
# RuntimeWarning(与实际是否安装 jax 无关), 这里显式声明框架避免误导读日志。
export NVTE_FRAMEWORK=pytorch
export WORK_SPACE=${GITHUB_WORKSPACE}
cd ${WORK_SPACE}/tests
pip install numpy==2.1.0
export CMAKE_PREFIX_PATH=/opt/dtk/lib64/cmake/amd_comgr/
export TE_PATH=${WORK_SPACE}
export LOG="${LOG:-${WORK_SPACE}/reports/logs}"
export REPORTS_DIR="${REPORTS_DIR:-${WORK_SPACE}/reports}"
export XML_LOG_DIR="${XML_LOG_DIR:-${REPORTS_DIR}/junit}"
mkdir -p "${LOG}" "${XML_LOG_DIR}"
TEST_SUITE=${TEST_SUITE:-0}
failed_entry=()
if [[ "${TEST_SUITE}" == 0 ]]; then
    XML_LOG_DIR=${XML_LOG_DIR}/L0_cppunittest bash ${WORK_SPACE}/qa/L0_cppunittest/test.sh || failed_entry+=("L0_cppunittest")

    XML_LOG_DIR=${XML_LOG_DIR}/L0_pytorch_debug_unittest bash ${WORK_SPACE}/qa/L0_pytorch_debug_unittest/test.sh || failed_entry+=("L0_pytorch_debug_unittest")

    XML_LOG_DIR=${XML_LOG_DIR}/L0_pytorch_unittest bash ${WORK_SPACE}/qa/L0_pytorch_unittest/test.sh || failed_entry+=("L0_pytorch_unittest")
else
    XML_LOG_DIR=${XML_LOG_DIR}/L1_pytorch_distributed_unittest bash ${WORK_SPACE}/qa/L1_pytorch_distributed_unittest/test.sh || failed_entry+=("L1_pytorch_distributed_unittest")
fi
if [ ${#failed_entry[@]} -ne 0 ]; then
    echo "Failed test suites (${#failed_entry[@]}):"
    printf '  %s\n' "${failed_entry[@]}"
    exit 1
fi
echo "All test suites passed."
exit 0
