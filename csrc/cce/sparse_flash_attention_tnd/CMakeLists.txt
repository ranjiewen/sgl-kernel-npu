sgl_register_operator(
    ID cce_sparse_flash_attention_tnd
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
foreach(tile IN ITEMS 16 32 64)
    if(tile EQUAL 16)
        set(keys 32)
    else()
        set(keys 64)
    endif()
    sgl_register_cce_kernel(
        ID cce_sparse_flash_attention_tnd
        ARCH 3510
        VARIANT m${tile}
        SOURCE op_kernel/sfa_tnd.cce
        COMPILE_DEFINITIONS
            SFA_BM=${tile} SFA_BN=${keys}
            sfa_tnd=sfa_tnd_m${tile}
            cce_launch_sfa_tnd=cce_launch_sfa_tnd_m${tile}
    )
endforeach()
