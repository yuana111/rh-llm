# Training Dataset Statistics
**Generated:** {"train": 235, "val": 31, "test": 36}

## Dataset Split
| Split | Samples | Percentage |
|-------|---------|------------|
| Train | 235 | 77.8% |
| Validation | 31 | 10.3% |
| Test | 36 | 11.9% |
| **Total** | **302** | **100%** |

## High-TMR Modules (score > 0.3)
| Split | High-TMR | Percentage |
|-------|----------|------------|
| Train | 235 | 100.0% |
| Validation | 31 | 100.0% |
| Test | 36 | 100.0% |

## Average Code Length
- Train: 5188 characters
- Validation: 3194 characters

## Sample Training Entry
```json
{
  "instruction": "Generate a radiation-hardened Verilog module for DemoSDRAM_sdram_ctrl_tmr_avalon_0_0_sdram_ctrl_tmr_scrubber with TMR protection.",
  "input": "This is a Verilog module named 'DemoSDRAM_sdram_ctrl_tmr_avalon_0_0_sdram_ctrl_tmr_scrubber'. The module implements Triple Modular Redundancy (TMR) for radiation hardening. It has 6 input signals. It ...",
  "output": "module DemoSDRAM_sdram_ctrl_tmr_avalon_0_0_sdram_ctrl_tmr_scrubber\n   (rstn_i,\n    clk_i,\n    en_i,\n    mem_ready_i,\n    rd_grnt_i,\n    rd_done_i,\n    scrub_rd_req_o,\n    scrubbing_o,\n    scrubbing_addr_o,\n    scrubbing_state_o);\n  input rstn_i;\n  input clk_i;\n  input en_i;\n  input mem_ready_i;\n  in..."
}```

