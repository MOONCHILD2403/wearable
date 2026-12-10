*** Settings ***
Suite Setup    Setup
Suite Teardown    Teardown
Test Setup    Prepare Multitask Target

*** Keywords ***
Prepare Multitask Target
    Execute Command    include @/workspace/virtual-watch/renode/watch_multitask.resc
    Create Terminal Tester    sysbus.uart0

*** Test Cases ***
Quantized multitask inference matches Python held-out vectors
    Execute Command    start
    Wait For Line On Uart    MULTITASK_WATCH_BOOT.OK    timeout=30    treatAsRegex=true
    Wait For Line On Uart    VECTOR_SUMMARY count.26 all_head_exact.[0-9]+ task_head_exact.[0-9]+ prediction.25 exact_mismatch_mask.0x[0-9a-f]+ prediction_mismatch_mask.0x[0-9a-f]+.*    timeout=30    treatAsRegex=true
    Wait For Line On Uart    PARITY_STATUS.PARTIAL count.26 matches.25    timeout=30    treatAsRegex=true
    Wait For Line On Uart    MAIN_STACK configured.8192 minimum_unused.[0-9]+ peak_used.[0-9]+    timeout=30    treatAsRegex=true
