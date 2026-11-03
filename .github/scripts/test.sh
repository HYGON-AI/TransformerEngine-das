#!/bin/bash
source /opt/dtk/env.sh
export WORK_SPACE=${GITHUB_WORKSPACE}
cd ${WORK_SPACE}/tests
pip install numpy==2.1.0
export CMAKE_PREFIX_PATH=/opt/dtk/lib64/cmake/amd_comgr/

export LOG="${LOG:-${WORK_SPACE}/reports/logs}"
export REPORTS_DIR="${REPORTS_DIR:-${WORK_SPACE}/reports}"
export XML_LOG_DIR="${XML_LOG_DIR:-${REPORTS_DIR}/junit}"
mkdir -p "${LOG}" "${XML_LOG_DIR}"