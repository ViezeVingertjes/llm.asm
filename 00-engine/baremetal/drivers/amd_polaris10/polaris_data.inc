; ============================================================================
; drivers/amd_polaris10/polaris_data.inc - Polaris driver data (data section)
; ============================================================================

; --- Hand-assembled gfx803 (GCN3 encoding, VI) M2 smoke kernel ---------------
; s[0:1] = kernarg (COMPUTE_USER_DATA_0/1), s2 = workgroup id X, v0 = tid.x
; kernarg: +0 V# (16 B, raw buffer over out[]), +16 base (u32)
; Check with: python3 tools/check_gfx803.py  (llvm-mc -mcpu=gfx803)
align 256, db 0
pol_kernel:
    dd 0xc00a0100, 0x00000000   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    dd 0xc0020200, 0x00000010   ; s_load_dword s8, s[0:1], 0x10
    dd 0xbf8c007f               ; s_waitcnt lgkmcnt(0)
    dd 0x8e098802               ; s_lshl_b32 s9, s2, 8
    dd 0x32020009               ; v_add_u32_e32 v1, vcc, s9, v0
    dd 0x10040283               ; v_mul_u32_u24_e32 v2, 3, v1
    dd 0x32040408               ; v_add_u32_e32 v2, vcc, s8, v2
    dd 0x24060282               ; v_lshlrev_b32_e32 v3, 2, v1
    dd 0xe0701000, 0x80010203   ; buffer_store_dword v2, v3, s[4:7], 0 offen
    dd 0xbf8c0f70               ; s_waitcnt vmcnt(0)
    dd 0xbf810000               ; s_endpgm
    times 8 dd 0xbf800000       ; s_nop 0 (instruction prefetch padding)
pol_kernel_end:
POL_KERNEL_SIZE equ (pol_kernel_end - pol_kernel)

; --- amdgpu firmware, copied from /lib/firmware/amdgpu by the Makefile -------
; The SMU loads the gfx/SDMA images (polaris_smu.inc); the SMC image is chosen
; at run time from SMU_FIRMWARE.SMU_SEL and the PCI revision (kicker parts).
align 16, db 0
pol_fw_rlc:
    incbin "build/polaris10_rlc.bin"
pol_fw_rlc_end:
POL_FW_RLC_SIZE equ (pol_fw_rlc_end - pol_fw_rlc)
align 16, db 0
pol_fw_mec:
    incbin "build/polaris10_mec.bin"
pol_fw_mec_end:
POL_FW_MEC_SIZE equ (pol_fw_mec_end - pol_fw_mec)
align 16, db 0
pol_fw_ce:
    incbin "build/polaris10_ce.bin"
pol_fw_ce_end:
POL_FW_CE_SIZE equ (pol_fw_ce_end - pol_fw_ce)
align 16, db 0
pol_fw_pfp:
    incbin "build/polaris10_pfp.bin"
pol_fw_pfp_end:
POL_FW_PFP_SIZE equ (pol_fw_pfp_end - pol_fw_pfp)
align 16, db 0
pol_fw_me:
    incbin "build/polaris10_me.bin"
pol_fw_me_end:
POL_FW_ME_SIZE equ (pol_fw_me_end - pol_fw_me)
align 16, db 0
pol_fw_sdma:
    incbin "build/polaris10_sdma.bin"
pol_fw_sdma_end:
POL_FW_SDMA_SIZE equ (pol_fw_sdma_end - pol_fw_sdma)
align 16, db 0
pol_fw_sdma1:
    incbin "build/polaris10_sdma1.bin"
pol_fw_sdma1_end:
POL_FW_SDMA1_SIZE equ (pol_fw_sdma1_end - pol_fw_sdma1)
align 16, db 0
pol_fw_smc:
    incbin "build/polaris10_smc.bin"
pol_fw_smc_end:
POL_FW_SMC_SIZE equ (pol_fw_smc_end - pol_fw_smc)
align 16, db 0
pol_fw_smc_sk:
    incbin "build/polaris10_smc_sk.bin"
pol_fw_smc_sk_end:
POL_FW_SMC_SK_SIZE equ (pol_fw_smc_sk_end - pol_fw_smc_sk)
align 16, db 0
pol_fw_k_smc:
    incbin "build/polaris10_k_smc.bin"
pol_fw_k_smc_end:
POL_FW_K_SMC_SIZE equ (pol_fw_k_smc_end - pol_fw_k_smc)
align 16, db 0
pol_fw_k2_smc:
    incbin "build/polaris10_k2_smc.bin"
pol_fw_k2_smc_end:
POL_FW_K2_SMC_SIZE equ (pol_fw_k2_smc_end - pol_fw_k2_smc)

; --- gfx803 kernel pack (kernels/gfx803, built by tools/build_gfx803.py) -------
align 256, db 0
pol_g803_blob:
    incbin "build/gfx803_kernels.bin"
align 16, db 0
pol_g803_tests:
    incbin "build/gfx803_tests.bin"
align 16, db 0
pol_m3_absmask:   times 4 dd 0x7fffffff
pol_m3_f1:        dd 0x3f800000         ; 1.0
pol_m3_f3:        dd 0x40400000         ; 3.0
pol_m3_invdim:    dd 0x3a800000         ; 1/1024
pol_m3_eps:       dd 0x358637bd         ; 1e-6

; --- Strings -----------------------------------------------------------------
k_pol_none:    db `GPU: no AMD Polaris (1002:67df/6fdf/67c4/67c7) found\r\n`,0
k_pol_nommio:  db `POLARIS: BAR0/BAR5 not assigned or not described by firmware\r\n`,0
k_pol_fixbar:  db `POLARIS: firmware gave no BAR2/BAR5 size, using 2 MiB / 256 KiB for BDF=`,0
k_pol_cmd:     db `POLARIS PCI_CMD=`,0
k_pol_vram:    db `BAR0(VRAM)=`,0
k_pol_len:     db ` len=`,0
k_pol_db:      db ` BAR2(DB)=`,0
k_pol_mmio:    db ` BAR5(MMIO)=`,0
k_pol_memsize: db `CONFIG_MEMSIZE(MiB)=`,0
k_pol_fbloc:   db ` MC_VM_FB_LOCATION=`,0
k_pol_gbaddr:  db ` GB_ADDR_CONFIG=`,0
k_pol_grbm:    db `GRBM_STATUS=`,0
k_pol_srbm:    db ` SRBM_STATUS=`,0
k_pol_mec:     db ` CP_MEC_CNTL=`,0
k_pol_rlc:     db ` RLC_CNTL=`,0
k_pol_vmctx0:  db ` VM_CONTEXT0_CNTL=`,0
k_pol_temp:    db `SMC CTF_TEMP(C)=`,0
k_pol_fbmc:    db `M2 FB MC base=`,0
k_pol_vbytes:  db ` VRAM bytes=`,0
k_pol_work:    db `M2 work MC=`,0
k_pol_workcpu: db ` CPU=`,0
k_pol_alias:   db `M2 BAR0/VRAM alias mismatch MM_DATA=`,0
k_pol_mecok:   db `M2 SMU loaded ucodes, RLC restarted, MEC enabled. MEC ver=`,0
k_pol_hqdok:   db `M2 HQD ME1/P0/Q0 VMID0 CP_HQD_ACTIVE=`,0
k_pol_launch:  db `M2 Launching 256-thread gfx803 kernel on REAL Polaris (ZERO LINUX) PM4 dwords=`,0
k_pol_fenceok: db `M2 RELEASE_MEM fence signaled rptr=`,0
k_pol_pass:    db `*** M2 PASS: 256/256 gfx803 THREADS VERIFIED ON POLARIS (ZERO LINUX!) *** out[0]=`,0
k_pol_o255:    db ` out[255]=`,0
k_pol_mis:     db `M2 GCN MISMATCH tid=`,0
k_pol_got:     db ` got=`,0
k_pol_exp:     db ` exp=`,0
k_pol_tmo:     db `M2 fence TIMEOUT (2 s)`,0
k_pol_rerun:   db `GPU: the Polaris bring-up already ran on this boot; reset the machine to run it again`,0
k_pol_act:     db `HQD_ACTIVE=`,0
k_pol_rptr:    db ` PQ_RPTR=`,0
k_pol_wptr:    db ` PQ_WPTR=`,0
k_pol_pqc:     db ` PQ_CONTROL=`,0
k_pol_dbc:     db ` DB_CONTROL=`,0
k_pol_dbap:    db ` DB_APER_EN=`,0
k_pol_grbm2:   db ` GRBM_STATUS2=`,0
k_pol_cpcst:   db `CPC_STATUS=`,0
k_pol_cpcbusy: db ` CPC_BUSY=`,0
k_pol_cpcstall: db ` CPC_STALL1=`,0
k_pol_cpfst:   db ` CPF_STATUS=`,0
k_pol_cpfbusy: db ` CPF_BUSY=`,0
k_pol_rlcstat: db ` RLC_STAT=`,0
k_pol_rlcgpm:  db ` RLC_GPM_STAT=`,0
k_pol_cpsched: db ` RLC_CP_SCHED=`,0
k_pol_hdump:   db `MEC1 HEADER_DUMP: `,0
k_pol_smcpc:   db `SMC_PC=`,0
k_pol_smcpc2:  db ` SMC_PC'=`,0
k_pol_fwflags: db ` FW_FLAGS=`,0
k_pol_rcuev:   db ` RCU_UC_EVENTS=`,0
k_pol_smcrst:  db ` SMC_RST=`,0
k_pol_smcclk:  db ` SMC_CLK0=`,0
k_pol_hqderr:  db ` HQD_ERROR=`,0
k_pol_smc_pc:  db `SMC_PC=`,0
k_pol_smufw:   db ` SMU_FIRMWARE=`,0
k_pol_smc_running: db `SMC RAM firmware already running`,0
k_pol_fw_smc:  db `SMC: uploading polaris10_smc.bin`,0
k_pol_fw_ksmc: db `SMC: uploading polaris10_k_smc.bin (P20 kicker)`,0
k_pol_fw_k2smc: db `SMC: uploading polaris10_k2_smc.bin (P30 kicker)`,0
k_pol_fw_smcsk: db `SMC: uploading polaris10_smc_sk.bin`,0
k_pol_smustat: db `SMU_STATUS=`,0
k_pol_smc_up:  db `SMC started PC=`,0
k_pol_softregs: db `SMU soft_regs_start=`,0
k_pol_smumsg:  db `SMU_DRAM_ADDR resp=`,0
k_pol_toc:     db `SMU TOC entries=`,0
k_pol_tocmc:   db ` TOC MC=`,0
k_pol_loadmsg: db `LoadUcodes resp=`,0
k_pol_ldstat:  db ` UcodeLoadStatus=`,0
k_pol_sdma_ok: db `M2b SDMA0 ring alive (WRITE_LINEAR) via `,0
k_pol_sdma_db: db `doorbell 0x1E0`,0
k_pol_sdma_mmio: db `MMIO RB_WPTR`,0
k_pol_sdma_dbfail: db `M2b SDMA0 doorbell test timed out, trying MMIO RB_WPTR`,0
k_pol_sf32:    db `SDMA F32_CNTL=`,0
k_pol_sstat:   db ` STATUS=`,0
k_pol_srptr:   db ` RPTR=`,0
k_pol_swptr:   db ` WPTR=`,0
k_pol_sdb:     db ` DB=`,0
k_pol_swb:     db ` rptr_wb=`,0
k_pol_saplo:   db `MC SYS_APER_LO=`,0
k_pol_saphi:   db ` SYS_APER_HI=`,0
k_pol_mxl1:    db ` MX_L1_TLB=`,0
k_pol_agpset:  db `M2b AGP identity aperture, WC sysmem pool PA=`,0
k_pol_agptop:  db ` AGP_TOP=`,0
k_pol_ctx0:    db ` VM_CTX0_CNTL=`,0
k_pol_agpbad:  db `M2b no usable sysmem pool below the FB MC range, PA=`,0
k_pol_s2v_bad: db `M2b sysmem->VRAM MISMATCH dword=`,0
k_pol_s2v_ok:  db `M2b SDMA sysmem->VRAM 1 MiB OK last=`,0
k_pol_v2s_bad: db `M2b VRAM->sysmem MISMATCH dword=`,0
k_pol_v2s_ok:  db `M2b SDMA VRAM->sysmem 1 MiB OK first=`,0
k_pol_m2b_pass: db `*** M2b PASS: SDMA sysmem<->VRAM + compute->sysmem (256/256) *** out[255]=`,0
k_pol_sdma_tmo: db `M2b SDMA fence TIMEOUT fence=`,0
k_pol_sdma_seq: db ` want=`,0
k_pol_m2c_pass: db `*** M2c PASS: HAL alloc/dma_copy/fill_launch/submit/wait_u64 - 1024 gfx803 threads *** out[1023]=`,0
k_pol_hfence:  db ` HAL fence=`,0
k_pol_m3_up:   db `M3 gfx803 kernel pack uploaded to VRAM at `,0
k_pol_m3_va:   db `M3 k_vec_add_128    `,0
k_pol_m3_rn:   db `M3 k_rmsnorm_256    `,0
k_pol_m3_gv:   db `M3 k_gemv_f32_4w    `,0
k_pol_m3_am:   db `M3 k_argmax_fast_p1+p2 `,0
k_pol_m3_ok:   db `OK  `,0
k_pol_m3_fail: db `FAIL`,0
k_pol_m3_err:  db ` maxerr=`,0
k_pol_m3_bad:  db ` bad=`,0
k_pol_m3_id:   db `id=`,0
k_pol_m3b:     db `M3b `,0
k_pol_m3_sp:   db `  `,0
k_pol_m3_buf:  db ` buf=`,0
k_pol_m3b_pack: db `M3b test pack missing or bad`,0
k_pol_m3b_pass: db `*** M3b PASS: gfx803 Qwen3.5 decode kernels match the Python reference ***`,0
k_pol_q35_path: dw __utf16__('\EFI\llmasm\QWEN35.GGUF'),0
k_pol_q35_loading: db 'Loading \EFI\llmasm\QWEN35.GGUF: ',0
k_pol_q35_ple: db 'The packed model has a PLE shard: not supported here, use the disk map',13,10,0
k_pol_q35_missing: db 'No \EFI\llmasm\QWEN35.GGUF on the boot volume: the qwen35 engine will not start',13,10,0
k_pol_q35_overlap: db 'GGUF or sysmem pool overlaps the engine arena VA 0x400000-0x2400000: engine skipped',13,10,0
k_pol_disk_path: dw __utf16__('\EFI\llmasm\QWEN35.MAP'),0
k_pol_disk_loading: db 'Loading a disk map: ',0
k_pol_ple_path: dw __utf16__('\EFI\llmasm\PLE.MAP'),0
k_pol_ple_model: db 'PLE table on disk: ',0
k_pol_ple_ext: db ', extents ',0
k_pol_ple_ok: db 'disk: PLE map checked (',0
k_pol_ple_other: db 'PLE.MAP names another disk than QWEN35.MAP: PLE table not used',0
k_pol_disk_model: db 'model on disk: ',0
k_pol_disk_hdr: db 'header ',0
k_pol_disk_ext: db ' KiB, extents ',0
k_pol_disk_bad: db 'not a valid disk map (tools/model_disk_map.py): not used',13,10,0
k_pol_disk_noctl: db 'disk: no AHCI controller usable for the model map',0
k_pol_disk_nodisk: db 'disk: no SATA disk has the GPT disk GUID of QWEN35.MAP',0
k_pol_disk_moved: db 'disk: the model file changed or moved (extent at file offset ',0
k_pol_disk_moved2: db '): run tools/model_disk_map.py again',0
k_pol_disk_ok: db 'disk: AHCI port ',0
k_pol_disk_ok2: db ', model map checked (',0
k_pol_disk_ok3: db ' extents)',0
k_pol_disk_err: db 'disk: read failed  TFD=',0
k_pol_ncq_none: db 'disk: no NCQ (controller or disk), PLE rows one at a time',0
k_ncq_t_start:  db 'N',0
k_ncq_t_done:   db 'n',0
k_ncq_t_tmo:    db 'T',0
k_ncq_t_err:    db 'E',0
k_pol_ncq_yes:  db 'disk: NCQ, queue depth ',0
k_pol_ncq_is:   db ' IS=',0
k_pol_ncq_serr: db ' SERR=',0
k_pol_ncq_sact: db ' SACT=',0
k_pol_ncq_fb:   db 'disk: PLE batch one row at a time, reason ',0
k_pol_ncq_off:  db ' offset ',0
k_pol_ncq_err:  db 'disk: NCQ PLE read failed, one row at a time from now on  TFD=',0
k_pol_disk_err_is: db ' IS=',0
k_pol_q35_vram: db `M3c engine VRAM past the BAR window: bytes=`,0
k_pol_q35_go:  db `M3c starting the qwen35 engine (gfx803 kernels) at 0x400000`,0
k_pol_m4_start: db `M4 SMC DPM  boot: `,0
k_pol_m4_after: db `M4 forced top levels: `,0
k_pol_m4_sclk: db `sclk(MHz)=`,0
k_pol_m4_mclk: db ` mclk(MHz)=`,0
k_pol_m4_temp: db ` temp(C)=`,0
k_pol_m4_pwr: db ` pkg(W)=`,0
k_pol_m4_avs: db ` avfs=`,0
; polaris_post.inc
align 8
pol_pciio_guid: dd 0x4cf5b200
                dw 0x68b8, 0x4ca5
                db 0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a
pol_h_count:    dq 0
pol_h_buf:      dq 0
pol_pciio:      dq 0
pol_post_loc:   dq 0, 0, 0, 0
pol_post_tmp:   dd 0
pol_rom_n:      dd 0
pol_rom_ids:    times POL_MAX_DEV+1 dq 0  ; bus << 8 | devfn, VBIOS FNV-1a (0 ends)
k_pol_post_bus:    db `POST RX 580 bus=`,0
k_pol_post_rom: db ` vbios=`,0
k_pol_post_before: db ` memsize=`,0
k_pol_post_dry:    db ` | atom dry=`,0
k_pol_post_real:   db ` | atom real=`,0
k_pol_post_ops:    db ` ops=`,0
k_pol_post_rd:     db ` rd=`,0
k_pol_post_wr:     db ` wr=`,0
k_pol_post_far:    db ` far=`,0
k_pol_post_calls:  db ` calls=`,0
k_pol_post_hash:   db ` hash=`,0
k_pol_post_after:  db ` | memsize after=`,0
k_pol_post_norom:  db ` no ATOM ROM`,0
k_pol_post_dryfail: db ` | dry run failed: not POSTed`,0
; device/vendor dwords POST accepts (the SKUs of pci_ids.inc), 0 ends
pol_post_ids:      dd 0x67df1002, 0x6fdf1002, 0x67c41002, 0x67c71002, 0
pol_post_dry_res:  dd 0
align 8
pol_trace_guid: dd 0x6c6c6d61
                dw 0x736d, 0x4f53
                db 0x80, 0x00, 0x70, 0x6f, 0x73, 0x74, 0x00, 0x01
k_pol_trace_name: dw __utf16__('LlmPost'), 0
k_pol_gpus_name: dw __utf16__('LlmGpus'), 0
pol_gpus_size: dq 0
pol_trace_n:   dd 0
align 8
pol_trace_buf: times 30 dq 0
%include "drivers/amd_polaris10/polaris_atom_data.inc"
k_pol_m4_cg:   db `M4 clock gating:`,0
k_pol_cg_mgcg: db ` MGCG_OVERRIDE=`,0
k_pol_cg_cgcg: db ` CGCG_CGLS=`,0
k_pol_cg_3d:   db ` CGCG_CGLS_3D=`,0
k_pol_cg_cp:   db ` CP_MEM_SLP=`,0
k_pol_cg_rlc:  db ` RLC_MEM_SLP=`,0
k_pol_cg_hdp:  db ` HDP_MEM_LS=`,0
; EnableClockGatingFeature masks (smu74.h), 0-ended: MC MGCG/LS, SDMA
; MGCG/LS, HDP MGCG/LS, BIF LS/MGCG, DRM LS, ROM; then GFX CGCG, CGLS,
; 3D CG, 3D LS, MGCG (CPF | RLC | others), RLC LS, CP LS
k_pol_cg_masks:
    dd 0x4, 0x8, 0x10, 0x20, 0x80, 0x100, 0x1, 0x400, 0x200, 0x2
    dd 0x00010000, 0x00020000, 0x00200000, 0x00400000, 0x001c0000
    dd 0x00800000, 0x01000000
    dd 0
; GCCACConfig_Polaris10 (smu7_powertune.c): GC_CAC_CNTL command writes, 0-ended
k_pol_gc_cac:
    dd 0x00060013, 0x00860013, 0x01060013, 0x01860013, 0x02060013
    dd 0x02860013, 0x03060013, 0x03860013, 0x04060013
    dd 0x000E0013, 0x008E0013, 0x010E0013, 0x018E0013, 0x020E0013
    dd 0x00100013, 0x00900013, 0x01100013, 0x01900013, 0x02100013, 0x02900013
    dd 0
k_pol_m4_steps: db `M4 steps 1-3 regs a-n tables A-F: `,0
k_pol_m4_ramp: db `M4 sclk level:MHz/plane1 mV/plane2 mV`,0
k_pol_m4_mramp: db `M4 mclk level:MHz`,0
k_pol_m4_msgs: db `M4 SMC msgs (id:resp)`,0
k_pol_m4_partial: db `M4 FAILED part-way: clock / voltage state unknown, this card is left out (no workload)`,0
k_pol_m4_mismatch: db `M4 no local DPM capture matches this card (polaris_dpm_board.inc): boot clocks`,0
k_pol_m3_oom:  db `M3 out of HAL memory`,0
k_pol_m3_pass: db `*** M3a PASS: 5 gfx803 decode kernels match the CPU reference on Polaris ***`,0
k_pol_wbr:     db `rptr_report=`,0
k_pol_fence:   db ` fence(BAR)=`,0
k_pol_fmm:     db ` fence(MM_DATA)=`,0
k_pol_o0:      db ` out[0]=`,0
k_pol_err:     db `POLARIS M2 ERR step=`,0
k_pol_card:    db `GPU `,0
k_pol_q35_at:  db ` from MC `,0
k_pol_fwant:   db ` GPU timeout, fence wanted `,0
k_pol_fhave:   db ` fence is `,0
k_pol_flate:   db `  after 2 s more: arrived=`,0
k_pol_ibbase:  db `HUNG IB_BASE=`,0
k_pol_ibbasehi: db ` HI=`,0
k_pol_ibsize:  db ` IB_SIZE=`,0
k_pol_ibrptr:  db ` IB_RPTR=`,0
k_pol_pqrptr:  db ` PQ_RPTR=`,0
k_pol_pqwptr:  db ` PQ_WPTR=`,0
k_pol_wfact:   db ` WF_ACTIVE=`,0
k_pol_fbmove:  db `VRAM moved: MC_VM_FB_LOCATION=`,0
k_pol_sapdef:  db ` SAP_DEF=`,0
k_pol_hdpnb:   db ` HDP_NS_BASE=`,0
k_pol_hdpni:   db ` INFO=`,0
k_pol_hdpns:   db ` SIZE=`,0
k_pol_vgamb:   db ` VGA_MEM_BASE=`,0
k_pol_vgahdp:  db ` VGA_HDP=`,0
k_pol_vgarc:   db ` VGA_RENDER=`,0
k_pol_bus:     db ` bus=`,0

; --- Driver state (lives in the writable data image) --------------------------
; Shared by every card: the coherent sysmem pool (each card's AGP aperture
; maps the same pages) and the HAL vtable.
align 8, db 0
pol_sys_pa:       dq 0                  ; coherent sysmem pool (loader, PA == GPU VA)
pol_sys_cur:      dq 0                  ; HAL sysmem bump allocator (0: not set up)
pol_sys_end:      dq 0
pol_gpu_ops:      times 8 dq 0          ; hal/gpu_ops.inc vtable (pol_hal_publish)
pol_dev_cur:      dd 0                  ; card whose state is in the block below
pol_vram_total_mib: dd 0                ; pol_telemetry_all: VRAM of every card
pol_vram_used_mib:  dd 0                ; and how much of it is allocated
pol_dev_count:    dd 0                  ; cards found by gpu_probe
pol_q35_ndev:     dd 0                  ; engine devices (cards that passed)
pol_q35_devs:     times POL_MAX_DEV db 0 ; engine device -> card
pol_q35_free:     times POL_MAX_DEV dq 0 ; free engine VRAM per engine device
pol_disk_map:     dq 0                  ; QWEN35.MAP in RAM (0: the GGUF itself is in RAM)
pol_disk_map_size: dq 0
pol_ple_map:      dq 0                  ; PLE.MAP in RAM (0: no PLE table on disk)
pol_map_tmp:      dq 0
pol_disk_buf:     dq 0                  ; ENV_DISK_BUF
pol_disk_dma:     dq 0                  ; AHCI command list, FIS, command table, a sector
pol_ahci_abar:    dq 0
pol_ncq_buf:      dq 0                  ; NCQ command tables + rows (PLE_NCQ_BYTES)
pol_ncq_off:      db 0                  ; 1: no NCQ PLE reads (unsupported or failed)
pol_ncq_why:      db 0
pol_ahci_op:      db 0x25               ; pol_ahci_cmd's ATA command
pol_ahci_port:    dq 0                  ; registers of the port holding the model
pol_ahci_portno:  dd 0
pol_gpus_want:    dd 0                  ; NV variable LlmGpus: cards (0: engine decides), bit 8: skip card 0
pol_dev_ok:       times POL_MAX_DEV db 0 ; card passed M2..M3b
; Per card: pol_dev_select swaps this block with the card's slot.
align 16, db 0
pol_dev_begin:
pol_m2_vram:      dq 0, 0, 0            ; m2_vram_base/cur/limit (state.inc) of this card
pol_mmio:         dq 0
pol_mmio_len:     dq 0
pol_vram_bar:     dq 0
pol_vram_bar_len: dq 0
pol_db_bar:       dq 0
pol_fb_mc:        dq 0
pol_vram_bytes:   dq 0
pol_work_off:     dq 0
pol_work_cpu:     dq 0
pol_work_mc:      dq 0
pol_step:         dd 0
pol_wptr:         dd 0
pol_pm4_dw:       dd 0
pol_last:         dd 0
pol_smu_fw:       dd 0
pol_mec_jt_off:   dd 0
align 8, db 0
pol_smc_img:      dq 0
pol_smc_img_len:  dd 0                  ; its file bytes (pol_smc_pick)
pol_engines_up:   db 0                  ; M2 started the SMU/MEC/SDMA: no rerun
align 8, db 0
pol_fw_cur:       dq 0
pol_toc_ptr:      dq 0
pol_mec_mc:       dq 0
pol_pci_rec:      dq 0                  ; this card's pci_list record (+0 devfn, +1 bus, +4 id)
pol_ecam:         dq 0                  ; and its config space (ECAM)
pol_sdma_wptr:    dd 0
pol_sdma_seq:     dd 0
pol_sdma_db:      db 0
pol_m2b_ok:       db 0
pol_hal_ready:    db 0
align 8, db 0
pol_hal_seq:      dq 0                  ; last submit fence value
pol_m3_code:      dq 0                  ; gfx803 blob in VRAM
pol_m3_karg:      dq 0
pol_m3_ib:        dq 0
pol_m3_w0:        dq 0
pol_m3_seed:      dd 0
pol_m3_maxerr:    dd 0
pol_m3_bad:       dd 0
pol_m3_fails:     db 0
align 8, db 0
pol_m3b_va:       times 16 dq 0         ; GPU VA of each buffer of a test case
pol_m3b_cpu:      times 16 dq 0         ; and its CPU address
pol_m3b_ok:       dd 0
pol_m4_bad:       dd 0
pol_smc_dpm:      db 0
pol_m4_opt:       db 0                  ; pol_m4_msg_opt in flight
align 8, db 0
pol_dpm_brd:      dq 0                  ; this card's DPM capture (M4)
pol_q35_vram_cur: dq 0                  ; engine VRAM past the BAR (pol_q35_alloc)
pol_q35_vram_end: dq 0
pol_m3b_badbuf:   dd 0
align 8, db 0
pol_hal_pkt:      times 32 dd 0
align 16, db 0
pol_sdma_pkt:     times 512 dd 0
align 16, db 0
pol_pm4:          times 128 dd 0
align 16, db 0
pol_dev_end:
POL_DEV_BYTES equ pol_dev_end - pol_dev_begin
pol_dev_slots:    times POL_MAX_DEV * POL_DEV_BYTES db 0

align 4, db 0
%include "drivers/amd_polaris10/polaris_dpm_board.inc"
