; Part of gpu_init, shared by sm70 and sm61. rbx = g_gpu, r12d = card number; fails to .err6-.err12.
    ; Step 4: NV_ESC_CARD_INFO to find gpu_id & minor_number for gpu_index
    lea     rdi, [rel g_card_info]
    mov     rcx, CARDINFO_SIZE * 64
    call    zero_mem
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_card_info]
    call    do_ioctl
    test    rax, rax
    js      .err6

    ; Number valid devices by PCI domain, bus, slot and function. The RM
    ; array uses device-minor order, which can change across driver loads.
.select_card:
    lea     rsi,[rel g_card_info]
    mov     ecx,64
    mov     r8,-1                       ; lowest remaining PCI address
    xor     edi,edi                     ; selected record
.scan_cards:
    cmp     byte [rsi+CARDINFO_VALID],0
    je      .next_card
    mov     eax,[rsi+CARDINFO_PCI_DOMAIN]
    shl     rax,24
    mov     edx,[rsi+CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx,8
    or      rax,rdx
    cmp     rax,r8
    cmovb   rdi,rsi
    cmovb   r8,rax
.next_card:
    add     rsi,CARDINFO_SIZE
    dec     ecx
    jnz     .scan_cards
    test    rdi,rdi
    jz      .err7
    mov     rsi,rdi
    test    r12d,r12d
    jz      .found_card
    mov     byte [rdi+CARDINFO_VALID],0
    dec     r12d
    jmp     .select_card

.found_card:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rbx + GPU_ID], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rbx + GPU_MINOR], eax
    mov     rax, [rsi + CARDINFO_FB_SIZE]
    mov     [rbx + GPU_FB_SIZE], rax

    ; Build "/dev/nvidia<minor>" in g_dev_path
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .one_digit
    ; Two digits (minor >= 10)
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one_digit:
    add     al, '0'
    stosb
    mov     byte [rdi], 0

    ; Open /dev/nvidia<minor> + REGISTER_FD
    call    open_gpu_dev_fd
    test    rax, rax
    js      .err8
    mov     [rbx + GPU_FD_DEV], eax

    ; Step 5: NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_IDINFO_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_ID]
    mov     [rdx + CTRL_IDINFO_GPUID], eax
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     ecx, CTRL_IDINFO_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err9
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + CTRL_IDINFO_DEVINST]
    mov     [rbx + GPU_DEV_INST], eax

    ; Step 6: Alloc NV01_DEVICE_0, NV20_SUBDEVICE_0, NV01_MEMORY_VIRTUAL
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV0080_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_DEV_INST]
    mov     [rdx + NV0080_DEVICE_ID], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + NV0080_HCLIENT_SHARE], eax
    mov     dword [rdx + NV0080_VA_MODE], 0
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV01_DEVICE_0
    mov     ecx, NV0080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err10
    mov     [rbx + GPU_HDEVICE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV2080_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV20_SUBDEVICE_0
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NV2080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err11
    mov     [rbx + GPU_HSUBDEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVMEMVIRT_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, 0x0001ffffffffffff
    mov     [rdx + NVMEMVIRT_LIMIT], rax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_VIRTUAL
    mov     ecx, NVMEMVIRT_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err12
    mov     [rbx + GPU_HVIRTMEM], eax
