import yaml
import argparse
from run_perf import main
import time
import matplotlib.pyplot as plt
import shutil

DEFAULT_CONFIG_PATH = "configs/model-config/course_project/ablation-model-configs/base.yaml"
tmp_config_path = "configs/model-config/course_project/ablation-model-configs/tmp-base.yaml"
OUTPUT_PATH = "configs/model-config/course_project/ablation-model-configs/"
tmp_path = "configs/model-config/course_project/ablation-model-configs/tmp.yaml"

ABLATION_HW_PATH = "configs/model-config/course_project/ablation-model-configs/base_a100_80GB_1gpu.yaml"
TMP_HW_CONFIG_PATH = "configs/model-config/course_project/ablation-model-configs/tmp-base_a100_80GB_1gpu.yaml"

def parse_arguments():
    parser = argparse.ArgumentParser(description="...")
    parser.add_argument("-batch_scaling", action="store_true", help="")
    parser.add_argument("-context_scaling", action="store_true", help="")
    parser.add_argument("-dram_scaling", action="store_true", help="")
    # parser.add_argument("-sram_scaling", action="store_true", help="")
    return parser.parse_args()

def get_run_stats():
    # memory = {}
    # with open(MEMORY_OUTPUT_PATH, "r") as f:
    #     lines = f.read().splitlines()
    # memory["prefill"] = float(lines[-2])
    # memory["decode"] = float(lines[-1])
    # memory["max"] = max(memory["prefill"], memory["decode"])
    # return memory
    with open(tmp_path, "r") as f:
        data = yaml.safe_load(f)
    return data

# read and write back
def write_to_config(model_config_path, field, value):
    with open(model_config_path, "r") as f:
        config_data = yaml.safe_load(f)

    paths = field.split('.')
    cur_path = config_data
    for segment in paths[:-1]:
        cur_path = cur_path[segment]
        if cur_path == None:
            raise Exception("setting value of undefined path in %s: %s", model_config_path, field)

    cur_path[paths[-1]] = value

    with open(model_config_path, "w") as file:
        yaml.safe_dump(config_data, file, default_flow_style=False, sort_keys=False)

def scale_sram_config(hw_config_path, multiplier):
    with open(hw_config_path, "r") as f:
        config_data = yaml.safe_load(f)
    
    l2 = config_data["tech_param"]["SRAM-L2"]["size"]
    l1 = config_data["tech_param"]["SRAM-L1"]["size"]
    r = config_data["tech_param"]["SRAM-R"]["size"]

    config_data["tech_param"]["SRAM-L2"]["size"] = f"{int(l2.split(' ')[0]) * multiplier} MB"
    config_data["tech_param"]["SRAM-L1"]["size"] = f"{int(l1.split(' ')[0]) * multiplier} MB"
    config_data["tech_param"]["SRAM-R"]["size"] = f"{int(r.split(' ')[0]) * multiplier} MB"
    with open(hw_config_path, "w") as file:
            yaml.safe_dump(config_data, file, default_flow_style=False, sort_keys=False)


def reset_tmp_config():
    shutil.copy(DEFAULT_CONFIG_PATH, tmp_config_path)
    shutil.copy(ABLATION_HW_PATH, TMP_HW_CONFIG_PATH)


if __name__ == "__main__":
    args = parse_arguments()
    
    # Increase decode length and observe peak memory, decode fetch, and latency
    if args.context_scaling:
        # ~ 20 minutes
        tmp_config_path = "configs/model-config/course_project/ablation-model-configs/tmp-context-base.yaml"
        tmp_path = "configs/model-config/course_project/ablation-model-configs/tmp-context.yaml"

        open(f"{OUTPUT_PATH}/context_scale_output.txt", "w").close() # clear the file somehow
        reset_tmp_config()
        log_str = "\n\n==============================================Context length scaling results\nWith window:"
        # window_sizes = [512, 1024, 2048, 4096]
        prefill = 8192
        sizes = [2**7, 2**8, 2**9, 2 ** 10, 2 ** 11, 2 ** 12, 2**13, 2**14, 2**15, 2**16]
        plt_data = {}
        print(log_str)
        color = ["red", "orange"]
        fig, axs = plt.subplots(3, layout="constrained")
        fig.suptitle("Inference memory vs decode length(context)")

        for i in ["window", "global"]:
            for size in sizes:
                print("testing ", size)
                write_to_config(tmp_config_path, "model_param.seq_len", size + prefill)
                write_to_config(tmp_config_path, "model_param.decode_len", size)
                open(tmp_path, "w").close()
                # time.sleep(1)
                main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
                        '--model_config', tmp_config_path])
                stats = get_run_stats()
                log_str += f"\n{size}\n{stats}"
                print(stats)
                plt_data[size] = stats
                print("<<< Plt_data: ", plt_data, " sizes: ", sizes[:len(plt_data)])

            axs[0].plot(sizes, [plt_data[x]["prefill_peak"] for x in sizes], label=f'Prefill-{i}',  marker='o', color=color[0], linestyle=":")
            axs[0].plot(sizes,  [plt_data[x]["decode_peak"] for x in sizes], label=f'Decode-{i}',  marker='o', color=color[1], linestyle=":")

            # axs[1].plot(sizes, [plt_data[x]["decode_kv"] for x in sizes], label=f'Decode kv-{i})',  marker='o', color=color, linestyle=":")
            # axs[1].plot(sizes,  [plt_data[x]["prefill_kv"] for x in sizes], label=f'Prefill kv-{i}',  marker='o', color=color, linestyle="--")
            # axs[1].plot(sizes,  [plt_data[x]["decode_fetch"] for x in sizes], label=f'Decode fetch-{i}',  marker='o', color=color, linestyle="-")

            axs[1].plot(sizes, [plt_data[x]["prefill_time"] for x in sizes], label=f'Prefill-{i}',  marker='o', color=color[0], linestyle=":")
            axs[1].plot(sizes,  [plt_data[x]["decode_time"] for x in sizes], label=f'Decode-{i}',  marker='o', color=color[1], linestyle=":")

            axs[2].plot(sizes,  [plt_data[x]["decode_fetch"]/ (1024 ** 3) for x in sizes], label=f'Decode-fetch-{i}',  marker='o', color=color[0], linestyle="-")
            axs[2].plot(sizes,  [(plt_data[x]["decode_kv"]+plt_data[x]["prefill_kv"])/ (1024 ** 3) for x in sizes], label=f'Decode+prefill-store-{i}',  marker='o', color=color[1], linestyle="-")

            # reset for global attention
            color = ["blue", "green"]
            log_str += "\nGlobal:"
            reset_tmp_config()
            write_to_config(tmp_config_path, "model_param.attention.window.local_global_interval", 1)


        axs[0].set_xlabel("Sequence length")
        axs[0].set_title("Peak memory")
        axs[0].set_ylabel("Memory (GB)")
        axs[1].set_title("Latency")
        axs[1].set_ylabel("Time (s)")
        axs[2].set_title("KV memory")
        axs[2].set_ylabel("Memory (GB)")
        # fig.legend(loc="outside right upper", bbox_transform=fig.transFigure, ncol=1)

        plt.savefig("configs/model-config/course_project/ablation-model-configs/plot_context_scaling.png", 
                    dpi=300, bbox_inches="tight")
       
        with open(f"{OUTPUT_PATH}/context_scale_output.txt", "a") as handle:
            handle.write(log_str)

    # Binary search for the batch size that keeps peak memory under 80 GB
    if args.batch_scaling:
        # About ~15 min
        tmp_config_path = "configs/model-config/course_project/ablation-model-configs/tmp-batch-base.yaml"
        tmp_path = "configs/model-config/course_project/ablation-model-configs/tmp-batch.yaml"
        reset_tmp_config()
        mem_limit = 80 #GB
        depth_limit = 10
        prefill = 8192
        decode = 256
        write_to_config(tmp_config_path, "model_param.seq_len", decode + prefill)
        write_to_config(tmp_config_path, "model_param.decode_len", decode)

        results = {}
        color = ["red", "orange"]
        fig, axs = plt.subplots(3, layout="constrained")
        fig.suptitle("Scaling batch size (fixed sequence length)")
    
        open(f"{OUTPUT_PATH}/batch_scale_output.txt", "w").close() # clear the file somehow
        log_str = f"\n\n==============================================\nBatch size scaling results\nWith window (peak limit: {mem_limit}):"
        print(log_str)

        for i in ["window", "global"]:
            # binary search
            lower_bound = 4
            upper_bound = 128
            plt_data = {}
            test_batch = (upper_bound + lower_bound) // 2
            for _ in range(0, depth_limit):
                print("testing ", test_batch)
                write_to_config(tmp_config_path, "model_param.global_batch_size", test_batch)
                open(tmp_path, "w").close()
                # time.sleep(1)
                main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
                        '--model_config', tmp_config_path])
                stats = get_run_stats()
                stats["overall_peak"] = max(stats["prefill_peak"], stats["decode_peak"] )
                log_str += f"\n{test_batch}\n{stats}"
                print(stats)
                plt_data[test_batch] = stats

                if stats["overall_peak"] < mem_limit:
                    lower_bound = test_batch + 1
                elif stats["overall_peak"] > mem_limit:
                    upper_bound = test_batch - 1
                else:
                    lower_bound = upper_bound = test_batch

                if upper_bound <= lower_bound:
                    candidate = min(lower_bound, upper_bound)
                    if candidate not in plt_data:
                        write_to_config(tmp_config_path, "model_param.global_batch_size", candidate)
                        open(tmp_path, "w").close()
                        main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
                                                '--model_config', tmp_config_path])
                        stats = get_run_stats()
                        stats["overall_peak"] = max(stats["prefill_peak"], stats["decode_peak"] )
                        log_str += f"\n{candidate}\n{stats}"
                        plt_data[candidate] = stats

                    if plt_data[candidate]["overall_peak"] > mem_limit:
                        candidate -= 1
                    results[i] = candidate
                    break
                else:
                    test_batch = (upper_bound + lower_bound) // 2

            axs[0].plot(plt_data.keys(), [plt_data[size]["overall_peak"] for size in plt_data.keys()], label=f'Peak memory-{i}',  marker='o', color=color[0], linestyle=":")
            axs[1].plot(plt_data.keys(), [plt_data[size]["prefill_time"] for size in plt_data.keys()], label=f'Prefill time-{i}',  marker='o', color=color[0], linestyle=":")
            axs[2].plot(plt_data.keys(), [plt_data[size]["token_rate"] for size in plt_data.keys()], label=f'Tokens/s-{i}',  marker='o', color=color[0], linestyle=":")

            # reset for global attention
            color = ["blue", "green"]
            log_str += "\nGlobal:"
            reset_tmp_config()
            write_to_config(tmp_config_path, "model_param.attention.window.local_global_interval", 1)


        axs[0].set_xlabel("Batch size")
        axs[0].set_title("Peak memory")
        axs[0].set_ylabel("Memory (GB)")
        axs[1].set_title("Prefill time")
        axs[1].set_ylabel("Time (s)")
        axs[2].set_title("Output tokens/s")
        axs[2].set_ylabel("Tokens/s")
        # fig.legend(loc="outside right upper", bbox_transform=fig.transFigure, ncol=1)

        plt.savefig("configs/model-config/course_project/ablation-model-configs/batch_scaling.png", 
                    dpi=300, bbox_inches="tight")

        log_str += f"\nResults:\n{results}"
        with open(f"{OUTPUT_PATH}/batch_scale_output.txt", "a") as handle:
            handle.write(log_str)

        print(f"Batch scaling results under {mem_limit} GB peak:", results)

    # Shrink DRAM BW and see how much latency window saves
    if args.dram_scaling:
        tmp_config_path = "configs/model-config/course_project/ablation-model-configs/tmp-dram-base.yaml"
        tmp_path = "configs/model-config/course_project/ablation-model-configs/tmp-dram.yaml"
        open(f"{OUTPUT_PATH}/dram_scale_output.txt", "w").close() # clear the file somehow
        reset_tmp_config()
        log_str = "\n\n==============================================\nDRAM bandwidth scaling results\nWith window:"

        scales = ["125 GB", "250 GB", "500 GB", "1000 GB", "1986 GB", "3000 GB"]
        plt_data = {}
        print(log_str)
        color = ["red", "orange"]
        fig, axs = plt.subplots(2, layout="constrained")
        # fig.suptitle("Inference memory vs decode length(context)")

        for i in ["window", "global"]:
            for scale in scales:
                print(f"testing {scale}x")
                open(tmp_path, "w").close()
                write_to_config(TMP_HW_CONFIG_PATH, "tech_param.DRAM.bandwidth", scale)
                # time.sleep(1)
                main(['--hardware_config', TMP_HW_CONFIG_PATH,
                        '--model_config', tmp_config_path]) # just to toggle local or global
                stats = get_run_stats()
                log_str += f"\n{scale}\n{stats}"
                print(stats)
                plt_data[scale] = stats
                print("<<< Plt_data: ", plt_data, " scales: ", scales[:len(plt_data)])

            axs[0].plot([int(scale.split(" ")[0]) for scale in scales], [plt_data[x]["prefill_time"] for x in scales], label=f'Prefill-{i}',  marker='o', color=color[0], linestyle=":")
            axs[0].plot([int(scale.split(" ")[0]) for scale in scales],  [plt_data[x]["decode_time"] for x in scales], label=f'Decode-{i}',  marker='o', color=color[1], linestyle=":")

            axs[1].plot([int(scale.split(" ")[0]) for scale in scales], [plt_data[x]["token_rate"] for x in scales], label=f'Tokens/s-{i}',  marker='o', color=color[0], linestyle=":")

            # reset for global attention
            color = ["blue", "green"]
            log_str += "\nGlobal:"
            reset_tmp_config()
            write_to_config(tmp_config_path, "model_param.attention.window.local_global_interval", 1)


        axs[1].set_xlabel("DRAM Bandwidth (GB)")
        axs[0].set_title("Latency")
        axs[0].set_ylabel("Time (s)")
        axs[1].set_title("Output tokens/s")
        axs[1].set_ylabel("Tokens/s")

        # axs[0].set_xscale('log')
        # axs[1].set_xscale('log')
        # fig.legend(loc="outside right upper", bbox_transform=fig.transFigure, ncol=1)

        plt.savefig("configs/model-config/course_project/ablation-model-configs/plot_dram_scaling.png", 
                    dpi=300, bbox_inches="tight")
       
        with open(f"{OUTPUT_PATH}/dram_scale_output.txt", "a") as handle:
            handle.write(log_str)
    
    # main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
    #        ' --model_config', 'configs/model-config/course_project/gemma_3_4b_inf.yaml'])

    # Increase SRAM sizes
    # Strange plots. Ignore.
    if False: #args.sram_scaling:

        open(f"{OUTPUT_PATH}/sram_scale_output.txt", "w").close() # clear the file somehow
        reset_tmp_config()
        log_str = "\n\n==============================================SRAM size scaling results\nWith window:"

        scales = [1, 64, 100, 128, 256, 1024] #4, 8]
        plt_data = {}
        print(log_str)
        color = ["red", "orange"]
        fig, axs = plt.subplots(2, layout="constrained")
        # fig.suptitle("Inference memory vs decode length(context)")

        for i in ["window", "global"]:
            for scale in scales:
                print(f"testing {scale}x")
                open(tmp_path, "w").close()
                scale_sram_config(TMP_HW_CONFIG_PATH, scale)
                # time.sleep(1)
                main(['--hardware_config', TMP_HW_CONFIG_PATH,
                        '--model_config', tmp_config_path]) # just to toggle local or global
                stats = get_run_stats()
                log_str += f"\n{scale}\n{stats}"
                print(stats)
                plt_data[scale] = stats
                print("<<< Plt_data: ", plt_data, " scales: ", scales[:len(plt_data)])

            axs[0].plot(scales, [plt_data[x]["prefill_time"] for x in scales], label=f'Prefill-{i}',  marker='o', color=color[0], linestyle=":")
            axs[0].plot(scales,  [plt_data[x]["decode_time"] for x in scales], label=f'Decode-{i}',  marker='o', color=color[1], linestyle=":")

            axs[1].plot(scales, [plt_data[x]["token_rate"] for x in scales], label=f'Tokens/s-{i}',  marker='o', color=color[0], linestyle=":")

            # reset for global attention
            color = ["blue", "green"]
            log_str += "\nGlobal:"
            reset_tmp_config()
            write_to_config(tmp_config_path, "model_param.attention.window.local_global_interval", 1)


        axs[1].set_xlabel("SRAM size scale factor")
        axs[0].set_title("Latency")
        axs[0].set_ylabel("Time (s)")
        axs[1].set_title("Output tokens/s")
        axs[1].set_ylabel("Tokens/s")
        # fig.legend(loc="outside right upper", bbox_transform=fig.transFigure, ncol=1)

        plt.savefig("configs/model-config/course_project/ablation-model-configs/plot_sram_scaling.png", 
                    dpi=300, bbox_inches="tight")
       
        with open(f"{OUTPUT_PATH}/sram_scale_output.txt", "a") as handle:
            handle.write(log_str)
    
    # main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
    #        ' --model_config', 'configs/model-config/course_project/gemma_3_4b_inf.yaml'])