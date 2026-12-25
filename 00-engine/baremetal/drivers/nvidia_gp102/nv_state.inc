; ============================================================================
; nv_state.inc - Variables of nv_host.inc
; ============================================================================
reserve_align 4096
nv_bss:         resb NV_END-NV_BSS
nv_text:        resb NV_TEXT
nv_kept:        resb NV_KEPT            ; see out_string
nv_data:        resq 1                  ; .data of the core as it was at first
nv_rsdp:        resd 1                  ; copy of the ACPI RSDP, below 4 GiB
nv_run:         resd 1                  ; number of the session
nv_loaded:      resb 1
nv_engine_ran:  resb 1
reserve_align 8
nv_regs:        resq 1                  ; BAR 0 while the engine runs: the panels only read
nv_pstate_fn:   resq 1                  ; set by the engine
reserve_align 8
nv_sensor_parms: resb 56                ; nv_sensors.inc: parameters for the core
nv_blind:       resd 1                  ; core parts that use the shared sensor
nv_sensor_step: resb 1
nv_sensor_ran:  resb 1                  ; the card was used
reserve_align 8
nv_session_state:                       ; nv_reset clears the below
nv_ctl:         resb NV_STATE_SIZE      ; the control device: no card
nv_gpu:         resb NV_STATE_SIZE
nv_worker:      resb H_SIZE             ; helpers
nv_timer:       resb H_SIZE
nv_irq:         resb H_SIZE
nv_work:        resq 2                  ; queue, by threadq_push
nv_dma_end:     resq 1                  ; the card reaches memory up to here
nv_blocks:      resq 1                  ; the core has, from os_alloc_mem and so on
nv_altstack:    resq 1
nv_inited:      resq 1
nv_work_left:   resd 1                  ; work queued or running
nv_spinlocks:   resd 1                  ; taken
nv_level:       resd 1                  ; see nv_printf
nv_kept_count:  resd 1                  ; characters since the core has the screen
nv_flushing:    resb 1
nv_screen_off:  resb 1                  ; the core has the screen
nv_screen_drew: resb 1                  ; draw_enabled before
nv_screen_lost: resb 1                  ; the core cannot give it back, so we do
reserve_align 8
nv_prog_stack:  resq 1                  ; for the core
nv_prog_sp:     resq 1                  ; ours, while a program runs
nv_prog_top:    resq 1                  ; end of what the program has mapped
nv_prog_linear: resq 1                  ; address from the last RM_MAP_MEMORY
nv_ops:         resb NV_OPS_SIZE
nv_prog_root:   resd 1                  ; its client, or 0
nv_session_state_end:
