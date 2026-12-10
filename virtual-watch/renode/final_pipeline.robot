*** Settings ***
Suite Setup    Setup
Suite Teardown    Teardown
Test Setup    Prepare Final Target

*** Keywords ***
Prepare Final Target
    Execute Command    include @/workspace/virtual-watch/renode/watch_final.resc
    Create Terminal Tester    sysbus.uart0

*** Test Cases ***
Final student and rule trigger run on held-out vectors
    Execute Command    start
    Wait For Line On Uart    FINAL_WATCH_BOOT.OK    timeout=60    treatAsRegex=true
    Wait For Line On Uart    FINAL_TENSORS input.2 output.6 type=int8 shape=1,10,256 quantization=validated    timeout=60    treatAsRegex=true
    Wait For Line On Uart    FINAL_PARITY vectors.10 exact_all_outputs.[0-9]+ task_prediction_agreement.[0-9]+.*    timeout=60    treatAsRegex=true
    Wait For Line On Uart    STUDENT2_POLICY no_candidate=RETAIN poor_quality=DEFER saturated_queue=SEND    timeout=60    treatAsRegex=true
    Wait For Line On Uart    MAIN_STACK configured.8192 minimum_unused.[0-9]+ peak_used.[0-9]+    timeout=60    treatAsRegex=true
    Wait For Line On Uart    FINAL_STATUS=OK    timeout=60    treatAsRegex=true
