sgl_register_operator(
    ID cce_sparse_flash_attention_tnd
    EXECUTION_UNIT CCE
    SUPPORTED_ARCHS 3510
    TORCH_ADAPTER torch_adapter.cpp
)
sgl_register_cce_kernel(
    ID cce_sparse_flash_attention_tnd
    ARCH 3510
    VARIANT default
    SOURCE op_kernel/sfa_tnd.cce
)
