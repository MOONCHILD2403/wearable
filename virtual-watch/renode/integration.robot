*** Settings ***
Suite Setup    Setup
Suite Teardown    Teardown
Test Setup    Prepare Virtual Watch

*** Keywords ***
Prepare Virtual Watch
    Execute Command    include @/workspace/virtual-watch/renode/watch.resc
    Create Terminal Tester    sysbus.uart0

Send IMU Sample
    [Arguments]    ${timestamp}    ${accel_z}=0.98
    Send Sensor Record    S,1,${timestamp},0,0,0,5,0,0,0,0
    Send Sensor Record    S,0,${timestamp},0,0,0,5,0,0,${accel_z},0

Send Sensor Record
    [Arguments]    ${record}    ${accepted}=1
    Write Line To Uart    ${record};
    Wait For Line On Uart    SENSOR_ACK accepted.${accepted}    timeout=30    treatAsRegex=true

Send Sensor Batch
    [Arguments]    ${body}    ${accepted}
    ${command}=    Catenate    SEPARATOR=    BATCH_BEGIN;    ${body}    BATCH_END;
    Write Line To Uart    ${command}
    Wait For Line On Uart    BATCH_ACK accepted.${accepted} rejected.0    timeout=60    treatAsRegex=true

Send IMU Batch
    [Arguments]    ${start}    ${count}    ${impact_a}=-1    ${impact_b}=-1    ${spike}=3.0
    ${body}=    Set Variable    ${EMPTY}
    FOR    ${i}    IN RANGE    ${count}
        ${timestamp}=    Evaluate    ${start} + ${i} * 20000
        ${accel_z}=    Set Variable If    ${i} == ${impact_a} or ${i} == ${impact_b}    ${spike}    0.98
        ${gyro}=    Catenate    SEPARATOR=    S,1,${timestamp},0,0,0,5,0,0,0,0;
        ${accel}=    Catenate    SEPARATOR=    S,0,${timestamp},0,0,0,5,0,0,${accel_z},0;
        ${body}=    Catenate    SEPARATOR=    ${body}    ${gyro}    ${accel}
        ${done}=    Evaluate    ${i} + 1
        IF    ${done} % 10 == 0 or ${done} == ${count}
            ${chunk_rows}=    Evaluate    min(10, ${count} - (${i} // 10) * 10)
            ${expected}=    Evaluate    ${chunk_rows} * 2
            Send Sensor Batch    ${body}    ${expected}
            ${body}=    Set Variable    ${EMPTY}
        END
    END

Send Accel Batch
    [Arguments]    ${start}    ${count}    ${value}=0.98
    ${body}=    Set Variable    ${EMPTY}
    FOR    ${i}    IN RANGE    ${count}
        ${timestamp}=    Evaluate    ${start} + ${i} * 20000
        ${record}=    Catenate    SEPARATOR=    S,0,${timestamp},0,0,0,5,0,0,${value},0;
        ${body}=    Catenate    SEPARATOR=    ${body}    ${record}
        ${done}=    Evaluate    ${i} + 1
        IF    ${done} % 10 == 0 or ${done} == ${count}
            ${chunk_rows}=    Evaluate    min(10, ${count} - (${i} // 10) * 10)
            Send Sensor Batch    ${body}    ${chunk_rows}
            ${body}=    Set Variable    ${EMPTY}
        END
    END

Send Modality Batch
    [Arguments]    ${modality}    ${start}    ${period}    ${count}    ${quality}    ${values}
    ${body}=    Set Variable    ${EMPTY}
    FOR    ${i}    IN RANGE    ${count}
        ${timestamp}=    Evaluate    ${start} + ${i} * ${period}
        ${record}=    Catenate    SEPARATOR=    S,${modality},${timestamp},${quality},${values};
        ${body}=    Catenate    SEPARATOR=    ${body}    ${record}
        ${done}=    Evaluate    ${i} + 1
        IF    ${done} % 10 == 0 or ${done} == ${count}
            ${chunk_rows}=    Evaluate    min(10, ${count} - (${i} // 10) * 10)
            Send Sensor Batch    ${body}    ${chunk_rows}
            ${body}=    Set Variable    ${EMPTY}
        END
    END

*** Test Cases ***
Embedded INT8 parity and integrated event pipeline
    Execute Command    start
    Wait For Line On Uart    VIRTUAL_WATCH_BOOT.OK    timeout=30    treatAsRegex=true
    Wait For Line On Uart    INPUT_QUANT scale.6036198/100000000 zero_point.-4    timeout=30    treatAsRegex=true
    Wait For Line On Uart    OUTPUT_QUANT scale.390625/100000000 zero_point.-128    timeout=30    treatAsRegex=true
    ${arena_match}=    Wait For Line On Uart    (TENSOR_ARENA used_bytes.[0-9]+ capacity_bytes.65536)    timeout=30    treatAsRegex=true
    Log To Console    ${arena_match}
    ${profile_match}=    Wait For Line On Uart    (PROFILE_CLOCK source.k_cycle_get_32 timer_hz.[0-9]+ timing_scope.Invoke_only)    timeout=30    treatAsRegex=true
    Log To Console    ${profile_match}
    Wait For Line On Uart    INFERENCE_STATUS.OK    timeout=30    treatAsRegex=true
    Wait For Line On Uart    PIPELINE_READY protocol.S    timeout=30    treatAsRegex=true
    FOR    ${index}    IN RANGE    6
        Write Line To Uart    V,${index};
        ${vector_match}=    Wait For Line On Uart    (VECTOR_RESULT index.${index} test_index.[0-9]+ true_class.[0-5] output.-?[0-9]+,-?[0-9]+,-?[0-9]+,-?[0-9]+,-?[0-9]+,-?[0-9]+ predicted.[0-5] timer_ticks.[0-9]+ latency_us.[0-9]+)    timeout=30    treatAsRegex=true
        Log To Console    ${vector_match}
        Wait For Line On Uart    VECTOR_STATUS index.${index} status.OK    timeout=30    treatAsRegex=true
    END
    Wait For Line On Uart    PARITY_STATUS.OK count.6    timeout=30    treatAsRegex=true
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    Send IMU Batch    1000000    350
    Write Line To Uart    STATUS;
    ${normal}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.[0-9]+.*events.0.*queue_depth.0.*sensor_ring_bytes.[0-9]+.*event_context_bytes.[0-9]+.*pipeline_object_bytes.[0-9]+)    timeout=30    treatAsRegex=true
    Log To Console    ${normal}
    Send IMU Batch    8000000    101    0    25    3.0
    Write Line To Uart    C,10000001;
    Wait For Line On Uart    CLOCK_ADVANCED timestamp.10000001    timeout=30    treatAsRegex=true
    Write Line To Uart    STATUS;
    ${event_status}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.[0-9]+.*events.1.*merged.[1-9][0-9]*.*queue_depth.1.*cnn.[1-9][0-9]*.*sensor_ring_bytes.[0-9]+.*event_context_bytes.[0-9]+)    timeout=30    treatAsRegex=true
    Log To Console    ${event_status}
    ${event_record}=    Wait For Line On Uart    (EVENT_RECORD id.EVT_00001 trigger_ts.8000000 start.3000000 end.10000000 trigger_mask.[0-9]+ trigger_reason.[a-z_]+ modality.0 activity_class.[0-5].*samples_acc.351 samples_gyro.351)    timeout=30    treatAsRegex=true
    Log To Console    ${event_record}
    Write Line To Uart    TX,FAIL;
    Wait For Line On Uart    MOCK_TX status.RETRY accepted.1    timeout=30    treatAsRegex=true
    Send IMU Batch    10100000    1    0    -1    3.2
    Write Line To Uart    C,12100001;
    Wait For Line On Uart    CLOCK_ADVANCED timestamp.12100001    timeout=30    treatAsRegex=true
    Write Line To Uart    STATUS;
    ${saturated}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.[0-9]+.*events.1.*queue_depth.1.*queue_saturated.1.*context_overflow.1.*retries.1)    timeout=30    treatAsRegex=true
    Log To Console    ${saturated}
    Write Line To Uart    TX,OK;
    Wait For Line On Uart    MOCK_TX status.DELIVERED accepted.1    timeout=30    treatAsRegex=true
    Write Line To Uart    STATUS;
    Wait For Line On Uart    PIPELINE_STATUS accepted.[0-9]+.*queue_depth.0.*delivered.1    timeout=30    treatAsRegex=true
    Wait For Line On Uart    MAIN_STACK size.8192 minimum_unused.[0-9]+ estimated_peak_used.[0-9]+    timeout=30    treatAsRegex=true

Replay validation rejects invalid input, preserves quality, and wraps bounded rings
    Execute Command    start
    Wait For Line On Uart    PIPELINE_READY protocol.S    timeout=30    treatAsRegex=true
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    Send IMU Batch    1000000    50
    Send Sensor Record    S,0,2000000,2,0,0,5,3.5,0,0,0
    Send Sensor Record    S,0,2020000,9,0,0,5,0,0,0.98,0    0
    Write Line To Uart    STATUS;
    ${quality}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.101 rejected.1 quality_corrected.0.*candidates.0 events.0.*cnn_masked.0.*cnn_insufficient.[1-9][0-9]*)    timeout=30    treatAsRegex=true
    Log To Console    ${quality}
    Send Accel Batch    3000000    100
    Write Line To Uart    STATUS;
    ${missing_gyro}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.201.*cnn_masked.[1-9][0-9]*)    timeout=30    treatAsRegex=true
    Log To Console    ${missing_gyro}
    Send Modality Batch    6    1000000    1000000    25    0,5,5,5    1000,0,0,0
    Write Line To Uart    STATUS;
    ${wrapped}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.226.*barometer_overwrite.4)    timeout=30    treatAsRegex=true
    Log To Console    ${wrapped}

Repeated replay is deterministic
    Execute Command    start
    Wait For Line On Uart    PIPELINE_READY protocol.S    timeout=30    treatAsRegex=true
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    FOR    ${run}    IN RANGE    2
        Send IMU Batch    1000000    101    0    -1    3.0
        Write Line To Uart    C,3000001;
        Wait For Line On Uart    CLOCK_ADVANCED timestamp.3000001    timeout=30    treatAsRegex=true
        Write Line To Uart    STATUS;
        ${event}=    Wait For Line On Uart    (EVENT_RECORD id.EVT_00001.*trigger_ts.1000000.*start.0.*end.3000000.*samples_acc.101 samples_gyro.101)    timeout=30    treatAsRegex=true
        Log To Console    ${event}
        IF    ${run} == 0
            Set Suite Variable    ${first_replay_event}    ${event}[Line]
        ELSE
            Should Be Equal    ${event}[Line]    ${first_replay_event}
        END
        Write Line To Uart    TX,OK;
        Wait For Line On Uart    MOCK_TX status.DELIVERED accepted.1    timeout=30    treatAsRegex=true
        Write Line To Uart    RESET;
        Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    END

Modality DSP triggers honor quality and slope thresholds
    Execute Command    start
    Wait For Line On Uart    PIPELINE_READY protocol.S    timeout=30    treatAsRegex=true
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    Send Modality Batch    2    1000000    15625    128    2,2,2,2    100,100,100,100
    Write Line To Uart    STATUS;
    ${ppg}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.128.*candidates.[1-9][0-9]*.*event_pending.1)    timeout=30    treatAsRegex=true
    Log To Console    ${ppg}
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    Send Sensor Record    S,4,1000000,0,5,5,5,1.0,0,0,0
    Send Sensor Record    S,4,1500000,0,5,5,5,1.3,0,0,0
    Write Line To Uart    STATUS;
    ${eda}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.2.*candidates.1.*event_pending.1)    timeout=30    treatAsRegex=true
    Log To Console    ${eda}
    Write Line To Uart    RESET;
    Wait For Line On Uart    REPLAY_RESET.OK    timeout=30    treatAsRegex=true
    Send Sensor Record    S,1,1000000,0,0,0,5,300,0,0,0
    Write Line To Uart    STATUS;
    ${gyro}=    Wait For Line On Uart    (PIPELINE_STATUS accepted.1.*candidates.1.*event_pending.1)    timeout=30    treatAsRegex=true
    Log To Console    ${gyro}

