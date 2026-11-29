import yaml
import argparse
from run_perf import main
import time
import matplotlib.pyplot as plt
import shutil

DEFAULT_CONFIG_PATH = "configs/model-config/course_project/ablation-model-configs/base.yaml"
TMP_CONFIG_PATH = "configs/model-config/course_project/ablation-model-configs/tmp-base.yaml"
OUTPUT_PATH = "configs/model-config/course_project/ablation-model-configs/"
TMP_PATH = "configs/model-config/course_project/ablation-model-configs/tmp.yaml"
# MEMORY_OUTPUT_PATH = "output/LLM/memory-summary/memory_capacity_comparison.txt"
# TIMING_OUTPUT_PATH = "output/LLM/LLM_inference_results.txt"

def parse_arguments():
    parser = argparse.ArgumentParser(description="...")
    parser.add_argument("-window_scaling", action="store_true", help="")
    parser.add_argument("-interval_scaling", action="store_true", help="")
    parser.add_argument("-context_scaling", action="store_true", help="")
    return parser.parse_args()

def get_run_stats():
    # memory = {}
    # with open(MEMORY_OUTPUT_PATH, "r") as f:
    #     lines = f.read().splitlines()
    # memory["prefill"] = float(lines[-2])
    # memory["decode"] = float(lines[-1])
    # memory["max"] = max(memory["prefill"], memory["decode"])
    # return memory
    with open(TMP_PATH, "r") as f:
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

    with open(TMP_CONFIG_PATH, "w") as file:
        yaml.safe_dump(config_data, file, default_flow_style=False, sort_keys=False)

def reset_tmp_config():
     shutil.copy(DEFAULT_CONFIG_PATH, TMP_CONFIG_PATH)


if __name__ == "__main__":
    args = parse_arguments()
    

    if args.context_scaling:
        # ~ 12 minutes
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
                write_to_config(TMP_CONFIG_PATH, "model_param.seq_len", size + prefill)
                write_to_config(TMP_CONFIG_PATH, "model_param.decode_len", size)
                open(TMP_PATH, "w").close()
                # time.sleep(1)
                main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
                        '--model_config', TMP_CONFIG_PATH])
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
            write_to_config(TMP_CONFIG_PATH, "model_param.attention.window.local_global_interval", 1)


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

    if args.window_scaling:
        reset_tmp_config()
        log_str = "\n\n==============================================\nWindow scaling results"
        # window_sizes = [512, 1024, 2048, 4096]
        window_sizes = [256, 1024]
        plt_prefill = []
        plt_decode = []
        print(log_str)

        for size in window_sizes:
            print("testing ", size)
            write_to_config(DEFAULT_CONFIG_PATH, "model_param.attention.window.window_size", size)
            open(TMP_PATH, "w").close()
            # time.sleep(1)
            main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
                  '--model_config', DEFAULT_CONFIG_PATH])
            memory_res = get_memory()
            log_str += f"\n{size}\n{memory_res}"
            print(memory_res)
            plt_prefill.append(memory_res["decode_fetch"])
            plt_decode.append(memory_res["decode_kv"])

        with open(OUTPUT_PATH, "a") as handle:
                handle.write(log_str)

        plt.plot(window_sizes, plt_prefill, label='Prefill peak', color='blue')
        plt.plot(window_sizes, plt_decode, label='Decode peak', color='red')
        plt.title("Peak inference memory vs window size")
        plt.xlabel("Attention window size")
        plt.ylabel("Peak memory (GB) (MEEEE update this)")

        plt.savefig("configs/model-config/course_project/ablation-model-configs/plot_window_scaling.png", 
                    dpi=300, bbox_inches="tight")


    # if args.interval_scaling:
    #     layer_intervals = [1, 2, 6, 12]

    # if args.context_length:
    #     context_lengths = [1024, 2048, 4096, 8192, 16384]

    # config_hardware_path = args.hardware_config
    # config_model_path = args.model_config
    # output_dir = DEFAULT_OUTPUT_DIR

    # # Read mode from the model configuration file
    # mode = get_mode_from_config(config_model_path)
    # exp_dir = os.path.join(output_dir, mode)

    # main(['--hardware_config', 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml',
    #        ' --model_config', 'configs/model-config/course_project/gemma_3_4b_inf.yaml'])