; ============================================================================
; drivers/amd_polaris10/polaris_dpm.inc - M4: SMU DPM at the rated clocks
;
; After M2 the SMC runs its firmware but DPM is off, so the card stays at its
; VBIOS boot clocks (sclk 300 MHz, mclk 300 MHz). Linux builds the DPM state
; from the VBIOS powerplay table with AtomBIOS command tables; here the result
; of that is captured from Linux (tools/polaris_dpm_capture.py ->
; polaris_dpm_board.inc) and replayed:
;   1. check the SMC image is the one the capture came from;
;   2. smu7_enable_dpm_tasks minus ULV, deep sleep, DIDT, CAC and power
;      containment: voltage control, voting clients, MC arb F0 -> F1, the
;      captured SRAM tables, SCLK control, SVI2, DPM start (SCLK + MCLK),
;      PCIe DPM off, thermal registers and SMC fan control;
;   3. force the top SCLK and MCLK levels (SetEnabledMask) and read back the
;      clocks with PPSMC_MSG_API_Get{Sclk,Mclk}Frequency (10 kHz units).
; ============================================================================

%define PPSMC_MSG_EnableThermalInterrupt 0x016
%define PPSMC_StartFanControl           0x05b
%define PPSMC_HasDisplay                0x05e
%define PPSMC_MSG_Voltage_Cntl_Enable   0x109
%define PPSMC_MSG_PCIeDPM_Disable       0x13d
%define PPSMC_MSG_SCLKDPM_SetEnabledMask 0x145
; pol_run_m4 results
POL_M4_SKIPPED  equ 0
POL_M4_APPLIED  equ 1
POL_M4_PARTIAL  equ 2

%ifndef POL_M4_SCLK_CAP
%define POL_M4_SCLK_CAP 99              ; SCLK DPM levels the ramp may use (tests)
%endif
%define PPSMC_MSG_MCLKDPM_SetEnabledMask 0x146
%define PPSMC_MSG_DPM_Enable            0x14e
%define PPSMC_MSG_MCLKDPM_Enable        0x150
%define PPSMC_MSG_MASTER_DeepSleep_OFF  0x190
%define PPSMC_MSG_API_GetSclkFrequency  0x200
%define PPSMC_MSG_API_GetMclkFrequency  0x201
%define PPSMC_MSG_DisableEDCController  0x317
%define PPSMC_Result_UnknownCmd         0xFE
%define PPSMC_MSG_EnableCac             0x053
%define PPSMC_MSG_TDCLimitEnable        0x169
%define PPSMC_MSG_PkgPwrLimitEnable     0x185
%define PPSMC_MSG_PkgPwrSetLimit        0x187
%define PPSMC_MSG_GetCurrPkgPwr         0x282
%define PPSMC_MSG_OverDriveSetTargetTdp 0x188
%define PPSMC_MSG_EnableClockGatingFeature 0x260
%define mmRLC_CGTT_MGCG_OVERRIDE        0xec48
%define mmRLC_CGCG_CGLS_CTRL_3D         0xec9d
%define mmCP_MEM_SLP_CNTL               0x3079
%define mmRLC_MEM_SLP_CNTL              0xec06
%define mmHDP_MEM_POWER_LS              0x0bd4
%define PPSMC_MSG_Didt_Block_Function   0x301
; Didt_Block_Function argument (smu7_enable_didt): SQ, TCP, TD and DB on,
; with DIDTBlock_Info = SQ_IR | TCP_IR | TD_PCC
%define POL_DIDT_BLOCKS                 0x01050303
%define mmDIDT_IND_INDEX                0x3280
%define mmDIDT_IND_DATA                 0x3281
%define mmGC_CAC_IND_INDEX              0x129a
%define mmGC_CAC_IND_DATA               0x129b
%define ixGC_CAC_CNTL                   0x0000
%define POL_NUM_SE                      4
%define PPSMC_MSG_EnableAvfs            0x26a
%define PPSMC_MSG_SetGBDroopSettings    0x305
%define PPSMC_MSG_ApplyAvfsCksOffVoltage 0x415
%define ixFEATURE_STATUS                0x3f010

; AVFS (adaptive voltage), on unless -DPOL_M4_NO_AVFS. As
; polaris10_thermal_avfs_enable: the GB droop settings from the VBIOS, then
; EnableAvfs, then on P20/P21 parts ApplyAvfsCksOffVoltage. Its tables came
; with the capture: BTCGB/AVFSGB and MaxVoltage in the DPM table, mean/sigma
; and SCLK offsets in their own regions. No BTC: Linux leaves avfs_btc_param
; at 0 on Polaris, so PerformBtc is never sent. Measured on this board:
; levels 3-6 run 100-175 mV lower, level 7 at 1162 mV (1150 without), same
; decode speed.
; PowerTune is on by default (-DPOL_M4_NO_POWERTUNE turns it off): GC CAC
; counter setup, the DIDT registers captured from Linux, Didt_Block_Function,
; CAC, TDC limit, package power limit and the VBIOS target TDP. Its package
; power estimate is calibrated: against Linux at the same forced top clocks
; it read 40 W more (96 against 56 W) and a wall meter showed 39 W more
; (160 against 121 W) while bare metal had no clock gating. Decode speed is
; the same (203.8 tok/s).
; Clock gating is on by default too (-DPOL_M4_NO_CG turns it off): the SMC
; runs it on Polaris, one EnableClockGatingFeature per feature Linux turns
; on. The CG registers then match Linux, the estimate at the forced top
; clocks drops to 55 W and the wall to 109.6 W (from 160 W).
; (API_GetSclkFrequency is an average: with POL_M4_SETTLE_MS 20 it reads
; below each level, ~1280 MHz at the top, with or without PowerTune.)
; package power limit in W (Linux amdgpu power1_cap on this board: 175 W)
%ifndef POL_M4_PWR_LIMIT_W
%define POL_M4_PWR_LIMIT_W 175
%endif
%define FAN_CONTROL_TABLE               1
; Pacing. -DPOL_M4_DEBUG restores the bring-up pacing: a pause before M4 and
; before each SMC message, so a photo shows how far it got if the screen goes
; dark. Either way the clock levels go up one at a time, each given
; POL_M4_SETTLE_MS for the SMC to reach it (VDDC follows the level).
%ifdef POL_M4_DEBUG
%define POL_M4_PAUSE_MS  5000
%define POL_M4_STEP_MS   300
%define POL_M4_SETTLE_MS 500
%else
%define POL_M4_PAUSE_MS  0
%define POL_M4_STEP_MS   0
%define POL_M4_SETTLE_MS 20
%endif
; POL_M4_MCLK 0: SCLK DPM only (memory stays at its boot clock).
; Levels are raised one at a time: jumping straight from the boot clock to
; the top SCLK level hung the card, stepping lets VDDC follow.
%ifndef POL_M4_MCLK
%define POL_M4_MCLK 1
%endif

%define ixGENERAL_PWRMGT                0xc0200000
%define GENERAL_PWRMGT_GLOBAL_PWRMGT_EN 0x1
%define GENERAL_PWRMGT_STATIC_PM_EN     0x2
%define GENERAL_PWRMGT_VOLT_PWRMGT_EN   0x400
%define ixSCLK_PWRMGT_CNTL              0xc0200008
%define SCLK_PWRMGT_OFF                 0x1
%define SCLK_RESET_BUSY_CNT             0x10
%define SCLK_RESET_SCLK_CNT             0x20
%define SCLK_DYNAMIC_PM_EN              0x200000
%define ixPWR_SVI2_PLANE1_LOAD          0xc0200280
%define ixPWR_SVI2_STATUS               0xc0200294
%define SVI2_PSI1                       0x20
%define SVI2_PSI0_EN                    0x40
%define ixLCAC_MC0_CNTL                 0xc0400130
%define ixLCAC_MC1_CNTL                 0xc040013c
%define ixLCAC_CPL_CNTL                 0xc0400160
%define mmMC_CG_CONFIG                  0x96f
%define mmMC_ARB_DRAM_TIMING            0x9dd
%define mmMC_ARB_DRAM_TIMING2           0x9de
%define mmMC_ARB_CG                     0x9fa
%define mmMC_ARB_DRAM_TIMING_1          0x9fc
%define mmMC_ARB_DRAM_TIMING2_1         0x9ff
%define mmMC_ARB_BURST_TIME             0xa02
%define mmMC_SEQ_CNTL_3                 0xd80
%define MC_SEQ_CNTL_3_CAC_EN            0x80000000
%define MC_CG_ARB_FREQ_F1               0x0b
%define SMU_HDR_SOFT_REGS               (0x20000 + 12*4)
%define SMU_HDR_DPM_TABLE               (0x20000 + 13*4)
%define SOFT_VOLTAGE_CHANGE_TIMEOUT     44

; bring-up step marker: print one character, then wait POL_M4_STEP_MS
%macro M4MARK 1
    mov al,%1
    call pol_m4_mark
%endmacro
pol_m4_mark:
    call emit
    ; fall through
; the bring-up pause between steps (none unless POL_M4_DEBUG)
pol_m4_step:
%if POL_M4_STEP_MS
    mov edi,POL_M4_STEP_MS
    jmp pol_delay_ms
%else
    ret
%endif

; eax -> short hex (no leading zeros)
pol_hex_short:
    push rbx
    push rcx
    mov ebx,eax
    mov ecx,8
.skip:
    cmp ecx,1
    je .dig
    test ebx,0xf0000000
    jnz .dig
    shl ebx,4
    dec ecx
    jmp .skip
.dig:
    rol ebx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,7
.e:
    call emit
    dec ecx
    jnz .dig
    pop rcx
    pop rbx
    ret

; pol_m4_msg_opt: a message the SMC firmware may not know: its "unknown
; command" (0xFE) is not a failure
pol_m4_msg_opt:
    mov byte [pol_m4_opt],1
    call pol_m4_msg
    mov byte [pol_m4_opt],0
    ret

; edi = message, esi = argument -> eax = response; prints " id:resp" and
; counts responses other than 1 in [pol_m4_bad]
pol_m4_msg:
    push rbx
    push r12
    mov ebx,edi
    mov r12d,esi
    mov al,' '
    call emit
    mov eax,ebx
    call pol_hex_short                  ; id first: the last one shown is the one in flight
    call pol_m4_step
    mov edi,ebx
    mov esi,r12d
    call pol_smc_msg
    mov r12d,eax
    cmp eax,1
    je .ok
    cmp byte [pol_m4_opt],0
    je .bad
    cmp eax,PPSMC_Result_UnknownCmd
    je .ok
.bad:
    inc dword [pol_m4_bad]
.ok:
    mov al,':'
    call emit
    mov eax,r12d
    call pol_hex_short
    mov eax,r12d
    pop r12
    pop rbx
    ret

; Print "sclk/plane1 mV/plane2 mV" for the current level.
pol_m4_level:
    mov edi,PPSMC_MSG_API_GetSclkFrequency
    xor esi,esi
    call pol_smc_msg
    PRD mmSMC_MSG_ARG_0
    xor edx,edx
    mov ecx,100
    div ecx
    call print_dec
    mov edi,ixPWR_SVI2_STATUS
    call pol_smc_rd
    push rax
    and eax,0xff
    call pol_m4_vid_mv
    pop rax
    shr eax,8
    and eax,0xff
    call pol_m4_vid_mv
    ret
; eax = SVI2 VID -> prints "/mV" (1550 - 6.25 * vid)
pol_m4_vid_mv:
    imul eax,eax,25
    mov ecx,6200
    sub ecx,eax
    mov eax,ecx
    shr eax,2
    push rax
    mov al,'/'
    call emit
    pop rax
    jmp print_dec

; Print "sclk=N mclk=N MHz temp=N C" from the SMC.
pol_m4_clocks:
    push rbx
    lea rdi,[k_pol_m4_sclk]
    call puts
    mov edi,PPSMC_MSG_API_GetSclkFrequency
    xor esi,esi
    call pol_smc_msg
    PRD mmSMC_MSG_ARG_0
    xor edx,edx
    mov ecx,100
    div ecx
    call print_dec
    lea rdi,[k_pol_m4_mclk]
    call puts
    mov edi,PPSMC_MSG_API_GetMclkFrequency
    xor esi,esi
    call pol_smc_msg
    PRD mmSMC_MSG_ARG_0
    xor edx,edx
    mov ecx,100
    div ecx
    call print_dec
    lea rdi,[k_pol_m4_temp]
    call puts
    call pol_query_telemetry
    mov eax,[hud_temp_c]
    call print_dec
    lea rdi,[k_pol_m4_avs]
    call puts
    mov edi,ixFEATURE_STATUS
    call pol_smc_rd
    shr eax,16                          ; FEATURE_STATUS.AVS_ON
    and eax,1
    call print_dec
    lea rdi,[k_pol_m4_pwr]
    call puts
    mov edi,PPSMC_MSG_GetCurrPkgPwr
    xor esi,esi
    call pol_smc_msg
    PRD mmSMC_MSG_ARG_0
    shr eax,8                           ; 8.8 W
    call print_dec
    call nl
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_run_m4 -> eax = POL_M4_SKIPPED (no matching capture: nothing written,
; boot clocks), POL_M4_APPLIED, or POL_M4_PARTIAL (a step failed after the
; SMC was touched: the card's clock / voltage state is unknown)
; ----------------------------------------------------------------------------
; DPM board descriptor (boards/b<bus><devfn>.inc, one per card, local to the
; machine it was captured on: see polaris_dpm_board.inc)
POL_DB_BUS      equ 0
POL_DB_DEVFN    equ 4
POL_DB_DIGEST   equ 8
POL_DB_SOFT     equ 12
POL_DB_TABLE    equ 16
POL_DB_SCLK     equ 20
POL_DB_MCLK     equ 24
POL_DB_DROOP    equ 28
POL_DB_CKS_OFF  equ 32
POL_DB_AVFS_ON  equ 36
POL_DB_TDP      equ 40
POL_DB_IX       equ 44
POL_DB_DIDT     equ 48
POL_DB_REGIONS  equ 52
POL_DB_NEXT     equ 56
POL_DB_SUBSYS   equ 60                  ; PCI subsystem id << 16 | subsystem vendor
POL_DB_ROMHASH  equ 64                  ; FNV-1a of the VBIOS part number strings (pol_post_all)
POL_DB_SCLK_MAX equ 68                  ; SCLK DPM levels M4 may use on this board

; pol_rom_hash_of_card -> eax: the VBIOS hash pol_post_all took for this
; card's PCI address (0 if none)
pol_rom_hash_of_card:
    mov rax,[pol_pci_rec]
    movzx ecx,byte [rax+1]              ; bus
    shl ecx,8
    mov cl,[rax]                        ; devfn
    lea rdx,[pol_rom_ids]
    xor eax,eax
.r:
    cmp dword [rdx+4],0
    je .out
    cmp [rdx],ecx
    je .hit
    add rdx,8
    jmp .r
.hit:
    mov eax,[rdx+4]
.out:
    ret

; pol_m4_sclk_levels -> eax: SCLK DPM levels M4 ramps through on this card:
; the board's levels, at most the capture's SCLK_MAX
pol_m4_sclk_levels:
    mov rax,[pol_dpm_brd]
    mov ecx,[rax+POL_DB_SCLK_MAX]
    mov eax,[rax+POL_DB_SCLK]
    cmp eax,ecx
    cmova eax,ecx
    ret

pol_run_m4:
    push rbx
    push r12
    push r13
    push r15
    mov r15,[pol_mmio]
    mov dword [pol_m4_bad],0
    lea rdi,[k_pol_m4_start]
    call puts
    call pol_m4_clocks
%if POL_M4_PAUSE_MS
    mov edi,POL_M4_PAUSE_MS
    call pol_delay_ms
%endif
    lea rdi,[k_pol_m4_steps]
    call puts
    ; 1. this card's capture (fused voltages are per chip), same SMC image
    mov rax,[pol_pci_rec]
    movzx ecx,byte [rax+1]              ; bus
    movzx edx,byte [rax]                ; devfn
    lea rbx,[pol_dpm_boards]
.board:
    cmp dword [rbx+POL_DB_BUS],-1
    je .mismatch
    cmp [rbx+POL_DB_BUS],ecx
    jne .board_next
    cmp [rbx+POL_DB_DEVFN],edx
    je .board_found
.board_next:
    mov eax,[rbx+POL_DB_NEXT]
    add rbx,rax
    jmp .board
.board_found:
    mov [pol_dpm_brd],rbx
    mov edi,0x20000
    call pol_smc_rd
    cmp eax,[rbx+POL_DB_DIGEST]
    jne .mismatch
    mov edi,SMU_HDR_SOFT_REGS
    call pol_smc_rd
    cmp eax,[rbx+POL_DB_SOFT]
    jne .mismatch
    mov edi,SMU_HDR_DPM_TABLE
    call pol_smc_rd
    cmp eax,[rbx+POL_DB_TABLE]
    jne .mismatch
    ; the same board model and VBIOS: PCI subsystem ids and VBIOS hash
    mov rax,[pol_ecam]
    test rax,rax
    jz .mismatch
    mov eax,[rax+0x2c]
    cmp eax,[rbx+POL_DB_SUBSYS]
    jne .mismatch
    call pol_rom_hash_of_card
    cmp eax,[rbx+POL_DB_ROMHASH]
    jne .mismatch

    ; 2a. ACPI power management + voltage control
    M4MARK '1'
    mov edi,ixGENERAL_PWRMGT
    mov esi,GENERAL_PWRMGT_STATIC_PM_EN
    mov edx,1
    call pol_smc_setbit
    M4MARK '2'
    mov edi,ixGENERAL_PWRMGT
    mov esi,GENERAL_PWRMGT_VOLT_PWRMGT_EN
    mov edx,1
    call pol_smc_setbit
    ; 2b. voting clients out of reset; captured indirect registers
    M4MARK '3'
    mov edi,ixSCLK_PWRMGT_CNTL
    mov esi,SCLK_RESET_SCLK_CNT
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixSCLK_PWRMGT_CNTL
    mov esi,SCLK_RESET_BUSY_CNT
    xor edx,edx
    call pol_smc_setbit
    mov rbx,[pol_dpm_brd]
    mov eax,[rbx+POL_DB_IX]
    add rbx,rax
    mov r13b,'a'
.ix:
    mov edi,[rbx]
    test edi,edi
    jz .ix_done
    mov al,r13b
    call pol_m4_mark
    inc r13b
    mov edi,[rbx]
    mov esi,[rbx+4]
    call pol_smc_wr
    add rbx,8
    jmp .ix
.ix_done:
%if POL_M4_MCLK
    ; 2c. MC arbiter: copy set F0 to F1 and switch to F1
    PRD mmMC_ARB_DRAM_TIMING
    PWR mmMC_ARB_DRAM_TIMING_1,eax
    PRD mmMC_ARB_DRAM_TIMING2
    PWR mmMC_ARB_DRAM_TIMING2_1,eax
    PRD mmMC_ARB_BURST_TIME
    mov ecx,eax
    and ecx,0x1f                        ; STATE0
    shl ecx,5
    and eax,~0x3e0
    or eax,ecx                          ; STATE1 = STATE0
    PWR mmMC_ARB_BURST_TIME,eax
    PRD mmMC_CG_CONFIG
    or eax,0xf
    PWR mmMC_CG_CONFIG,eax
    PRD mmMC_ARB_CG
    and eax,~0xff
    or eax,MC_CG_ARB_FREQ_F1
    PWR mmMC_ARB_CG,eax
%endif
    ; 2d. SRAM tables (VFT, arb timings, DPM, fan, soft registers, fuses)
    mov rbx,[pol_dpm_brd]
    mov eax,[rbx+POL_DB_REGIONS]
    add rbx,rax
    mov r13b,'A'
.region:
    mov edi,[rbx]
    test edi,edi
    jz .regions_done
    mov al,r13b
    call pol_m4_mark
    inc r13b
    mov edi,[rbx]
    mov r12d,[rbx+4]
    add rbx,8
    PWR mmSMC_IND_INDEX_11,edi
    PRD mmSMC_IND_ACCESS_CNTL
    or eax,SMC_IND_ACCESS_AUTO_INC_11
    PWR mmSMC_IND_ACCESS_CNTL,eax
.word:
    mov eax,[rbx]
    PWR mmSMC_IND_DATA_11,eax
    add rbx,4
    dec r12d
    jnz .word
    PRD mmSMC_IND_ACCESS_CNTL
    and eax,~SMC_IND_ACCESS_AUTO_INC_11
    PWR mmSMC_IND_ACCESS_CNTL,eax
    jmp .region
.regions_done:
    call nl
    lea rdi,[k_pol_m4_msgs]
    call puts
    ; 2e. display, EDC, SCLK control, SVI2, voltage controller, deep sleep
    mov edi,PPSMC_HasDisplay
    xor esi,esi
    call pol_m4_msg
    mov edi,PPSMC_MSG_DisableEDCController
    xor esi,esi
    call pol_m4_msg_opt                 ; Polaris10 SMC images answer 0xFE
    mov edi,ixSCLK_PWRMGT_CNTL
    mov esi,SCLK_PWRMGT_OFF
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixPWR_SVI2_PLANE1_LOAD
    mov esi,SVI2_PSI1
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixPWR_SVI2_PLANE1_LOAD
    mov esi,SVI2_PSI0_EN
    xor edx,edx
    call pol_smc_setbit
    mov edi,PPSMC_MSG_Voltage_Cntl_Enable
    xor esi,esi
    call pol_m4_msg
    mov edi,PPSMC_MSG_MASTER_DeepSleep_OFF
    xor esi,esi
    call pol_m4_msg
    ; 2f. smu7_start_dpm
    mov edi,ixGENERAL_PWRMGT
    mov esi,GENERAL_PWRMGT_GLOBAL_PWRMGT_EN
    mov edx,1
    call pol_smc_setbit
    mov edi,ixSCLK_PWRMGT_CNTL
    mov esi,SCLK_DYNAMIC_PM_EN
    mov edx,1
    call pol_smc_setbit
    mov rdi,[pol_dpm_brd]
    mov edi,[rdi+POL_DB_SOFT]
    add edi,SOFT_VOLTAGE_CHANGE_TIMEOUT
    mov esi,0x1000
    call pol_smc_wr
    mov edi,PPSMC_MSG_DPM_Enable
    xor esi,esi
    call pol_m4_msg
%if POL_M4_MCLK
    mov edi,PPSMC_MSG_MCLKDPM_Enable
    xor esi,esi
    call pol_m4_msg
    PRD mmMC_SEQ_CNTL_3
    or eax,MC_SEQ_CNTL_3_CAC_EN
    PWR mmMC_SEQ_CNTL_3,eax
    mov edi,ixLCAC_MC0_CNTL
    mov esi,0x5
    call pol_smc_wr
    mov edi,ixLCAC_MC1_CNTL
    mov esi,0x5
    call pol_smc_wr
    mov edi,ixLCAC_CPL_CNTL
    mov esi,0x100005
    call pol_smc_wr
    mov edi,1
    call pol_delay_ms
    mov edi,ixLCAC_MC0_CNTL
    mov esi,0x400005
    call pol_smc_wr
    mov edi,ixLCAC_MC1_CNTL
    mov esi,0x400005
    call pol_smc_wr
    mov edi,ixLCAC_CPL_CNTL
    mov esi,0x500005
    call pol_smc_wr
%endif
    mov edi,PPSMC_MSG_PCIeDPM_Disable
    xor esi,esi
    call pol_m4_msg
%ifndef POL_M4_NO_POWERTUNE
    ; 2f. PowerTune. First smu7_enable_didt_config: the GC CAC counter setup
    ;     (GCCACConfig_Polaris10, command writes to GC_CAC_CNTL in each shader
    ;     engine), the captured DIDT registers (control register last), then
    ;     Didt_Block_Function. Then smu7_enable_smc_cac,
    ;     smu7_enable_power_containment and smu7_power_control_set_level: CAC
    ;     power estimation, TDC limit, package power limit and target TDP
    ;     (W in 8.8). The BAPM/TDP parameters came with the captured DPM
    ;     table and fuses.
    xor ecx,ecx
.cac_se:
    mov eax,ecx
    shl eax,16
    or eax,0x60000000                   ; instance + SH broadcast, SE ecx
    PWR mmGRBM_GFX_INDEX,eax
    lea rbx,[k_pol_gc_cac]
.cac_w:
    mov edx,[rbx]
    test edx,edx
    jz .cac_se_done
    PWR mmGC_CAC_IND_INDEX,ixGC_CAC_CNTL
    PWR mmGC_CAC_IND_DATA,edx
    add rbx,4
    jmp .cac_w
.cac_se_done:
    inc ecx
    cmp ecx,POL_NUM_SE
    jb .cac_se
    PWR mmGRBM_GFX_INDEX,GRBM_GFX_INDEX_BROADCAST
    mov rbx,[pol_dpm_brd]
    mov eax,[rbx+POL_DB_DIDT]
    add rbx,rax
.didt:
    mov eax,[rbx]
    cmp eax,-1
    je .didt_done
    PWR mmDIDT_IND_INDEX,eax
    mov eax,[rbx+4]
    PWR mmDIDT_IND_DATA,eax
    add rbx,8
    jmp .didt
.didt_done:
    mov edi,PPSMC_MSG_Didt_Block_Function
    mov esi,POL_DIDT_BLOCKS
    call pol_m4_msg
    mov edi,PPSMC_MSG_EnableCac
    xor esi,esi
    call pol_m4_msg
    mov edi,PPSMC_MSG_TDCLimitEnable
    xor esi,esi
    call pol_m4_msg
    mov edi,PPSMC_MSG_PkgPwrLimitEnable
    xor esi,esi
    call pol_m4_msg
    mov edi,PPSMC_MSG_PkgPwrSetLimit
    mov esi,POL_M4_PWR_LIMIT_W << 8
    call pol_m4_msg
    mov edi,PPSMC_MSG_OverDriveSetTargetTdp
    mov rsi,[pol_dpm_brd]
    mov esi,[rsi+POL_DB_TDP]
    shl esi,8
    call pol_m4_msg
%endif
    ; 2g. thermal: SMC fan control from the captured fan table
    mov edi,PPSMC_MSG_EnableThermalInterrupt
    xor esi,esi
    call pol_m4_msg
%ifndef POL_M4_NO_AVFS
    ; 2h. AVFS, between the thermal alert and the fan table as in
    ;     smu7_start_thermal_controller
    mov edi,PPSMC_MSG_SetGBDroopSettings
    mov rsi,[pol_dpm_brd]
    mov esi,[rsi+POL_DB_DROOP]
    call pol_m4_msg
    mov edi,PPSMC_MSG_EnableAvfs
    xor esi,esi
    call pol_m4_msg
    mov rax,[pol_dpm_brd]
    mov eax,[rax+POL_DB_CKS_OFF]
    test eax,eax
    jz .avfs_done
    mov edi,PPSMC_MSG_ApplyAvfsCksOffVoltage
    xor esi,esi
    call pol_m4_msg
.avfs_done:
%endif
    mov edi,PPSMC_StartFanControl
    mov esi,FAN_CONTROL_TABLE
    call pol_m4_msg
%ifndef POL_M4_NO_CG
    ; 2i. clock gating, which Polaris hands to the SMC
    ;     (smu7_update_clock_gatings): one EnableClockGatingFeature per
    ;     feature Linux turns on for Polaris10 (vi.c cg_flags), in the order
    ;     of vi_common_set_clockgating_state_by_smu, then
    ;     gfx_v8_0_polaris_update_gfx_clock_gating
    lea rbx,[k_pol_cg_masks]
.cg:
    mov esi,[rbx]
    test esi,esi
    jz .cg_done
    mov edi,PPSMC_MSG_EnableClockGatingFeature
    call pol_m4_msg
    add rbx,4
    jmp .cg
.cg_done:
%endif
    call nl
    ; 3. SCLK: one level at a time up to the top, printing what the SMC
    ;    reports (MHz) and the SVI2 plane voltages (mV) at each step
    lea rdi,[k_pol_m4_ramp]
    call puts
    xor r13d,r13d
.ramp:
    mov al,' '
    call emit
    mov eax,r13d
    call print_dec
    mov al,':'
    call emit
    call pol_m4_step
    mov edi,PPSMC_MSG_SCLKDPM_SetEnabledMask
    mov esi,1
    mov ecx,r13d
    shl esi,cl
    call pol_smc_msg
    cmp eax,1
    je .ramp_ok
    inc dword [pol_m4_bad]
    mov al,'!'
    call emit
    call pol_hex_short
    jmp .ramp_end
.ramp_ok:
    mov edi,POL_M4_SETTLE_MS
    call pol_delay_ms
    call pol_m4_level
    inc r13d
    cmp r13d,POL_M4_SCLK_CAP
    jae .ramp_end
    call pol_m4_sclk_levels
    cmp r13d,eax
    jb .ramp
.ramp_end:
    call nl
%if POL_M4_MCLK
    ; 4. MCLK, one level at a time
    lea rdi,[k_pol_m4_mramp]
    call puts
    xor r13d,r13d
.mramp:
    mov al,' '
    call emit
    mov eax,r13d
    call print_dec
    mov al,':'
    call emit
    call pol_m4_step
    mov edi,PPSMC_MSG_MCLKDPM_SetEnabledMask
    mov esi,1
    mov ecx,r13d
    shl esi,cl
    call pol_smc_msg
    cmp eax,1
    je .mramp_ok
    inc dword [pol_m4_bad]
    mov al,'!'
    call emit
    call pol_hex_short
    jmp .mramp_end
.mramp_ok:
    mov edi,POL_M4_SETTLE_MS
    call pol_delay_ms
    mov edi,PPSMC_MSG_API_GetMclkFrequency
    xor esi,esi
    call pol_smc_msg
    PRD mmSMC_MSG_ARG_0
    xor edx,edx
    mov ecx,100
    div ecx
    call print_dec
    inc r13d
    mov rax,[pol_dpm_brd]
    cmp r13d,[rax+POL_DB_MCLK]
    jb .mramp
.mramp_end:
    call nl
%endif
    call nl
    mov edi,100
    call pol_delay_ms
    lea rdi,[k_pol_m4_after]
    call puts
    call pol_m4_clocks
    ; clock gating state (Linux on this board: ffffffe0 0001003f 0001003f
    ; 00020201 00020201 00000903)
    lea rdi,[k_pol_m4_cg]
    call puts
    PSHOW k_pol_cg_mgcg,mmRLC_CGTT_MGCG_OVERRIDE
    PSHOW k_pol_cg_cgcg,mmRLC_CGCG_CGLS_CTRL
    PSHOW k_pol_cg_3d,mmRLC_CGCG_CGLS_CTRL_3D
    PSHOW k_pol_cg_cp,mmCP_MEM_SLP_CNTL
    PSHOW k_pol_cg_rlc,mmRLC_MEM_SLP_CNTL
    PSHOW k_pol_cg_hdp,mmHDP_MEM_POWER_LS
    call nl
    mov eax,POL_M4_PARTIAL
    cmp dword [pol_m4_bad],0
    jne .out
    mov byte [pol_smc_dpm],1            ; pol_read_pkg_w may message the SMC
    mov eax,POL_M4_APPLIED
    jmp .out
.mismatch:
    lea rdi,[k_pol_m4_mismatch]
    call puts
    call nl
    mov eax,POL_M4_SKIPPED
.out:
    pop r15
    pop r13
    pop r12
    pop rbx
    ret
