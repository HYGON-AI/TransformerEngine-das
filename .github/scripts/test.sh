#!/bin/bash
source /opt/dtk/env.sh
export WORK_SPACE=${GITHUB_WORKSPACE}
cd ${WORK_SPACE}/tests
pip install numpy==2.1.0
export CMAKE_PREFIX_PATH=/opt/dtk/lib64/cmake/amd_comgr/
export TE_PATH=${WORK_SPACE}
export LOG="${LOG:-${WORK_SPACE}/reports/logs}"
export REPORTS_DIR="${REPORTS_DIR:-${WORK_SPACE}/reports}"
export XML_LOG_DIR="${XML_LOG_DIR:-${REPORTS_DIR}/junit}"
mkdir -p "${LOG}" "${XML_LOG_DIR}"

XML_LOG_DIR=${XML_LOG_DIR}/L0_cppunittest bash ${WORK_SPACE}/qa/L0_cppunittest/test.sh  > ${LOG}/L0_cppunittest.log 2>&1 &
PID1=$!
XML_LOG_DIR=${XML_LOG_DIR}/L0_pytorch_debug_unittest bash ${WORK_SPACE}/qa/L0_pytorch_debug_unittest/test.sh  > ${LOG}/L0_pytorch_debug_unittest.log 2>&1 &
PID2=$!
XML_LOG_DIR=${XML_LOG_DIR}/L0_pytorch_unittest bash ${WORK_SPACE}/qa/L0_pytorch_unittest/test.sh  > ${LOG}/L0_pytorch_unittest.log 2>&1 &
PID3=$!
XML_LOG_DIR=${XML_LOG_DIR}/L1_pytorch_distributed_unittest bash ${WORK_SPACE}/qa/L1_pytorch_distributed_unittest/test.sh  > ${LOG}/L1_pytorch_distributed_unittest.log 2>&1 &
PID4=$!
wait $PID1; RC1=$?
wait $PID2; RC2=$?
wait $PID3; RC3=$?
wait $PID4; RC4=$?
if [ $RC1 -ne 0 ] || [ $RC2 -ne 0 ] || [ $RC3 -ne 0 ] || [ $RC4 -ne 0 ]; then
    exit 1
fi
exit 0
