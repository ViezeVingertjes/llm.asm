; ============================================================================
; nv_sensors.inc - Let no part of the GPU stick to its lowest clock
;
; Each of the six core parts (GPCs) has a clock source that follows the lower of two
; voltage sensors: its own, and the one of the memory cells, which all share. A sensor
; that is broken gives 0, and then that part makes its lowest clock, about 700 MHz, and
; no tool shows it. The source can also look at the shared sensor alone. NVIDIA's core
; takes that choice from the ROM of the card and passes it to the firmware, so we
; change it where the core reads it, for those parts only.
;
; A sensor is on only while its source follows the voltage, so the card must run to
; know which are broken: start it, look, and if there are any, end the core and start
; it again with the change. If that start fails, or the registers do not show the
; change and a higher clock, a third start goes without it.
;
; The shared sensor does not see a drop of the voltage that is only in that part. Runs
; on one card; a long full load is not tested yet. See PORTING_GPU.md.
; ============================================================================
SENSOR_PARTS    equ 6
SENSOR_ALL      equ (1<<SENSOR_PARTS)-1
SENSOR_SHARED   equ 1<<SENSOR_PARTS     ; its bit, after those of the parts
SENSOR_FIRST_ID equ 3                   ; of the source of part 0

; Registers. They can be read at any time; we write none.
SOURCE_REGS     equ 0x1e0200            ; of part 0
SOURCE_STEP     equ 0x400
SOURCE_RESULT   equ 0x50                ; bits 8-16: the clock that it makes
SOURCE_REQUEST  equ 0x58                ; bits 0-1: sensors, 2-3: way, 4-12: clock
SOURCE_SENSOR   equ 0x94                ; bit 0: has given a value since it is on
SHARED_SENSOR   equ 0x136eb4
MISSING_PARTS   equ 0x21c1c
WAY_VOLTAGE     equ 1                   ; the source follows the voltage
LOOK_LOWEST     equ 1                   ; at both sensors
LOOK_SHARED     equ 3

%ifdef NV_FAKE_GPU
SENSOR_POLL_MS  equ 1                   ; its registers do not change
%else
SENSOR_POLL_MS  equ 10
%endif
SENSOR_POLLS    equ 500                 ; for all of it
SENSOR_SETTLE   equ 50                  ; after so many without a value it is broken. After
                                        ; the change too: the clocks can rise meanwhile

; nv_sensor_step
STEP_LOOK       equ 0                   ; the first start
STEP_CHANGED    equ 1                   ; with the change
STEP_OFF        equ 2                   ; the change did not work: no more of this

; Thread: nv_session_once as often as needed. rdi = its argument
nv_session:
    lea rsi,[nv_session_once]
; rdi = argument, rsi = function that runs one session
nv_sensors_sessions:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    mov dword [nv_blind],0
    mov byte [nv_sensor_step],STEP_LOOK
.next:
    mov bl,[nv_sensor_step]
    mov byte [nv_sensor_ran],0
    call nv_sensors_apply
    mov rdi,r12
    call r13
    cmp byte [nv_sensor_ran],0
    jne .ret
    cmp [nv_sensor_step],bl
    jne .next
    cmp bl,STEP_CHANGED
    jne .ret
    mov dword [nv_blind],0              ; the card did not start, or not with the change
    mov byte [nv_sensor_step],STEP_OFF
    nv_say k_nv_sensor_off
    jmp .next
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; Put the call in the core, or its own instruction back, for the parts in nv_blind.
; The core must not run.
nv_sensors_apply:
    mov eax,[nv_blind]
    shl eax,SENSOR_FIRST_ID
    mov rdi,NV_BLIND
    mov [rdi],eax
    mov rdi,NV_HOOK
    test eax,eax
    jz .back
    mov byte [rdi],0xe8                 ; call NV_SOURCE
    mov dword [rdi+1],HOOK_CALL
    ret
.back:
    cmp dword [rdi+1],HOOK_CALL         ; else it is not ours
    jne .ret
    mov dword [rdi],HOOK_BYTES
    mov byte [rdi+4],HOOK_BYTE_4
.ret:
    ret
HOOK_CALL       equ NV_SOURCE-(NV_HOOK+5)
HOOK_BYTES      equ 0x24448b49          ; mov rax,[r12+0x30], also in the Makefile
HOOK_BYTE_4     equ 0x30

; -> ZF = 1 if the core has its own instruction there. Clobbers rdi.
nv_sensors_original:
    mov rdi,NV_HOOK
    cmp dword [rdi],HOOK_BYTES
    jne .ret
    cmp byte [rdi+4],HOOK_BYTE_4
.ret:
    ret

; The card has started. rdi = stack for the core, rsi = the registers
; -> eax = 1: end it, and nv_session starts it again
nv_sensors:
    push rbx
    push rbp
    cmp byte [nv_sensor_step],STEP_OFF
    je .run
    mov rbx,rsi
    mov [nv_prog_stack],rdi
    mov ebp,-1
    call nv_sensors_boost
    test eax,eax
    jnz .no_boost
    call nv_sensors_read
    mov ebp,eax
    call nv_sensors_tell
    jmp .judge
.no_boost:
    mov edx,eax
    nv_say k_nv_sensor_boost
.judge:
    mov eax,ebp
    call nv_sensors_judge
    mov ebp,eax
    call nv_prog_clean                  ; that ends the boost too
    mov eax,ebp
    test eax,eax
    jnz .ret
.run:
    mov byte [nv_sensor_ran],1
    xor eax,eax
.ret:
    pop rbp
    pop rbx
    ret

; Ask for the highest clocks, as the engine does -> eax = 0, or the error. Our client is
; nv_prog_root: nv_prog_clean frees it.
nv_sensors_boost:
    call nv_prog_begin
    xor edi,edi
    mov esi,NV01_ROOT_CLIENT
    xor edx,edx
    call .alloc
    jnz .ret
    mov [nv_prog_root],ecx
    call .clear
    mov eax,[nv_gpu+NV_GPU_ID]
    mov [nv_sensor_parms+CTRL_IDINFO_GPUID],eax
    mov edi,[nv_prog_root]
    mov esi,NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov edx,CTRL_IDINFO_SIZE
    call .control
    jnz .ret
    mov eax,[nv_sensor_parms+CTRL_IDINFO_DEVINST]
    push rax
    call .clear
    pop rax
    mov [nv_sensor_parms+NV0080_DEVICE_ID],eax
    mov edi,[nv_prog_root]
    mov [nv_sensor_parms+NV0080_HCLIENT_SHARE],edi
    mov esi,NV01_DEVICE_0
    mov edx,NV0080_SIZE
    call .alloc
    jnz .ret
    call .clear
    mov edi,ecx
    mov esi,NV20_SUBDEVICE_0
    mov edx,NV2080_SIZE
    call .alloc
    jnz .ret
    mov edi,ecx
    mov dword [nv_sensor_parms+CTRL_BOOST_FLAGS],PERF_BOOST_FLAGS
    mov dword [nv_sensor_parms+CTRL_BOOST_DURATION],-1
    mov esi,NV2080_CTRL_CMD_PERF_BOOST
    mov edx,CTRL_BOOST_SIZE
    call .control
.ret:
    ret

; Preserves ecx
.clear:
    push rcx
    lea rdi,[nv_sensor_parms]
    mov ecx,NV0080_SIZE/8
    xor eax,eax
    rep stosq
    pop rcx
    ret

; edi = parent, esi = class, edx = bytes in nv_sensor_parms -> eax = error, ZF = 1 if
; none, and ecx = the new object
.alloc:
    lea r8,[nv_ops]
    mov dword [r8],NV_OP_ALLOC
    mov eax,[nv_prog_root]
    mov [r8+8+NVOS21_HROOT],eax
    mov [r8+8+NVOS21_HPARENT],edi
    mov dword [r8+8+NVOS21_HNEW],0
    mov [r8+8+NVOS21_HCLASS],esi
    xor eax,eax
    lea rcx,[nv_sensor_parms]
    test edx,edx
    cmovnz rax,rcx
    mov [r8+8+O64_PARAMS],rax
    mov qword [r8+8+O64_PARAMS+8],0     ; rights
    mov [r8+8+O64_PARAMS_SIZE],rdx      ; and no flags
    mov dword [r8+8+O64_STATUS],0
    call nv_op
    mov ecx,[nv_ops+8+NVOS21_HNEW]
    mov eax,[nv_ops+8+O64_STATUS]
    test eax,eax
    ret

; edi = object, esi = command, edx = bytes in nv_sensor_parms -> eax = error, ZF
.control:
    lea r8,[nv_ops]
    mov dword [r8],NV_OP_CONTROL
    mov eax,[nv_prog_root]
    mov [r8+8+NVOS54_HCLIENT],eax
    mov [r8+8+NVOS54_HOBJECT],edi
    mov [r8+8+NVOS54_CMD],esi
    mov dword [r8+8+NVOS54_FLAGS],0
    lea rax,[nv_sensor_parms]
    mov [r8+8+NVOS54_PARAMS],rax
    mov [r8+8+NVOS54_PARAMSSIZE],edx
    mov dword [r8+8+NVOS54_STATUS],0
    call nv_op
    mov eax,[nv_ops+8+NVOS54_STATUS]
    test eax,eax
    ret

; The functions below take rbx = the registers.

; %1 = register of the clock source of part ecx -> as nv_card_read
%macro source_read 1
    imul eax,ecx,SOURCE_STEP
    add eax,SOURCE_REGS+%1
    call nv_card_read
%endmacro

; eax = offset -> eax = value, CF = 1 if it is an error: all ones, or BAD in the upper
; bits. Clobbers edx.
nv_card_read:
    mov eax,[rbx+rax]
    cmp eax,-1
    je .bad
    mov edx,eax
    shr edx,20
    cmp edx,0xbad
    je .bad
    clc
    ret
.bad:
    stc
    ret

; -> eax = parts whose own sensor is broken, a bit for each, or -1: it cannot be told.
; Waits until all sources follow the voltage.
nv_sensors_read:
    push rbp
    push r12
    push r13
    mov r12d,SENSOR_POLLS
.begin:
    xor ebp,ebp                         ; the sensors that have given a value
    mov r13d,SENSOR_SETTLE
.look:
    mov eax,MISSING_PARTS
    call nv_card_read
    jc .wait
    test eax,SENSOR_ALL
    jnz .unknown                        ; not a chip that we know
    mov ecx,SENSOR_PARTS-1
.part:
    source_read SOURCE_REQUEST
    jc .wait
    shr eax,2
    and eax,3
    cmp eax,WAY_VOLTAGE
    jne .wait
    source_read SOURCE_SENSOR
    jc .wait
    and eax,1
    shl eax,cl
    or ebp,eax
    dec ecx
    jns .part
    mov eax,SHARED_SENSOR
    call nv_card_read
    jc .wait
    and eax,1
    shl eax,SENSOR_PARTS
    or ebp,eax
    cmp ebp,SENSOR_ALL|SENSOR_SHARED
    je .done
    dec r13d
    jz .done
    call .sleep
    jnz .look
    jmp .unknown
.wait:
    call .sleep
    jnz .begin
.unknown:
    mov eax,-1
    jmp .ret
.done:
    test ebp,SENSOR_SHARED              ; nothing else to look at
    jz .unknown
    mov eax,ebp
    not eax
    and eax,SENSOR_ALL
    cmp eax,SENSOR_ALL                  ; more likely we read them wrong
    je .unknown
.ret:
    pop r13
    pop r12
    pop rbp
    ret
.sleep:                                 ; -> ZF = 1: that was the last time
    mov edi,SENSOR_POLL_MS
    call os_delay
    dec r12d
    ret

; Print what each source does
nv_sensors_tell:
    push rbp
    push r12
    xor r12d,r12d
.part:
    imul ebp,r12d,SOURCE_STEP
    mov eax,[rbx+rbp+SOURCE_REGS+SOURCE_REQUEST]
    mov r9d,eax
    and r9d,3
    shr eax,4
    call .mhz
    mov ecx,eax
    mov eax,[rbx+rbp+SOURCE_REGS+SOURCE_RESULT]
    shr eax,8
    call .mhz
    mov r8d,eax
    mov edx,r12d
    nv_say k_nv_sensor_part
    inc r12d
    cmp r12d,SENSOR_PARTS
    jb .part
    pop r12
    pop rbp
    ret
.mhz:                                   ; steps of 405/32 MHz
    and eax,0x1ff
    imul eax,eax,405
    shr eax,5
    ret

; eax = what nv_sensors_read found -> eax = 1: this session must end. nv_session then
; starts with the change, or without it if it was there already.
nv_sensors_judge:
    push rbp
    mov ebp,eax
    cmp byte [nv_sensor_step],STEP_CHANGED
    je .changed
    cmp ebp,-1
    je .unknown
    test ebp,ebp
    jz .good
    mov edx,ebp
    nv_say k_nv_sensor_broken
    call nv_sensors_choices             ; does the ROM say what we know?
    jne .unknown
    call nv_sensors_original            ; and is this the core that we know?
    jne .other_core
    mov [nv_blind],ebp
    mov byte [nv_sensor_step],STEP_CHANGED
.end:
    mov eax,1
    pop rbp
    ret
.changed:
    cmp ebp,-1
    je .end
    mov eax,[nv_blind]
    not eax
    test ebp,eax                        ; another one is broken now
    jnz .end
    call nv_sensors_choices
    jne .end
    call nv_sensors_fast
    jc .end
    mov edx,[nv_blind]
    nv_say k_nv_sensor_changed
    jmp .run
.unknown:
    nv_say k_nv_sensor_unknown
    jmp .run
.other_core:
    nv_say k_nv_sensor_core
    jmp .run
.good:
    nv_say k_nv_sensor_good
.run:
    xor eax,eax
    pop rbp
    ret

; -> ZF = 1 if the parts in nv_blind look at the shared sensor, and all others at the
; lowest of both
nv_sensors_choices:
    xor ecx,ecx
.part:
    source_read SOURCE_REQUEST
    jc .bad
    and eax,3
    mov edx,LOOK_LOWEST
    mov esi,LOOK_SHARED
    bt [nv_blind],ecx
    cmovc edx,esi
    cmp eax,edx
    jne .ret
    inc ecx
    cmp ecx,SENSOR_PARTS
    jne .part
.ret:
    ret
.bad:
    or eax,1                            ; ZF = 0
    ret

; -> CF = 1 if a part in nv_blind makes less than 3/4 of the highest clock of the others:
; a part that sticks makes about a third
nv_sensors_fast:
    mov esi,511                         ; the least of those in nv_blind
    xor edi,edi                         ; the most of the others
    xor ecx,ecx
.part:
    source_read SOURCE_RESULT
    jc .ret
    shr eax,8
    and eax,0x1ff
    bt [nv_blind],ecx
    jc .changed
    cmp edi,eax
    cmovb edi,eax
    jmp .next
.changed:
    cmp esi,eax
    cmova esi,eax
.next:
    inc ecx
    cmp ecx,SENSOR_PARTS
    jb .part
    lea eax,[rdi+rdi*2]
    shl esi,2
    cmp esi,eax
.ret:
    ret

k_nv_sensor_part: db `NVIDIA: core part %u: asked for %u MHz, makes %u MHz, looks at sensors %u\n`,0
k_nv_sensor_good: db `NVIDIA: all voltage sensors work\n`,0
k_nv_sensor_broken: db `NVIDIA: broken voltage sensors, core parts=%#x\n`,0
k_nv_sensor_changed: db `NVIDIA: core parts=%#x use the shared voltage sensor\n`,0
k_nv_sensor_unknown: db `NVIDIA: the voltage sensors cannot be checked: nothing is changed\n`,0
k_nv_sensor_core: db `NVIDIA: the driver core has other code than expected: nothing is changed\n`,0
k_nv_sensor_off: db `NVIDIA: the shared voltage sensor could not be used: starting without that\n`,0
k_nv_sensor_boost: db `NVIDIA: no high clocks to check the voltage sensors, error %#x\n`,0
