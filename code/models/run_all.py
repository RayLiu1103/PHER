import argparse
import subprocess
import sys
import os


def run(cmd_list):
    print("\n>>> Running:", " ".join(cmd_list))
    subprocess.run(cmd_list, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task_name",
        type=str,
        choices=[
            'airfoil', 'amazon_employee', 'ap_omentum_ovary', 'german_credit',
            'higgs', 'housing_boston', 'ionosphere', 'lymphography',
            'messidor_features', 'openml_620', 'pima_indian', 'spam_base',
            'spectf', 'svmguide3', 'uci_credit_card', 'wine_red', 'wine_white',
            'openml_586', 'openml_589', 'openml_607', 'openml_616',
            'openml_618', 'openml_637'
        ],
        default="spectf",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tlt_epochs", type=int, default=100)
    parser.add_argument("--lcm_epochs", type=int, default=1000)
    parser.add_argument("--finetune_epochs", type=int, default=200)
    parser.add_argument("--ppo_epochs", type=int, default=10)

    args = parser.parse_args()

    py = sys.executable
    cwd = os.path.dirname(os.path.abspath(__file__))

    tlt_cmd = [
        py, os.path.join(cwd, "train_TLT.py"),
        "--task_name", args.task_name,
        "--gpu", str(args.gpu),
        "--seed", str(args.seed),
        "--batch_size", "256",
        "--lr", "0.001",
        "--epochs", str(args.tlt_epochs),
        "--train_top_k", "200",
        "--top_k", "20",
        "--new_gen", "200",
        "--mask_whole_op_p", "0.0",
        "--mask_op_p", "0.0",
        "--disorder_p", "0.0",
        "--num", "10",
        "--max_step_size", "5",
        "--rl_search", "False",
        "--eval", "False"
    ]
    run(tlt_cmd)

    lcm_cmd = [
        py, os.path.join(cwd, "train_LCM.py"),
        "--task_name", args.task_name,
        "--gpu", str(args.gpu),
        "--seed", str(args.seed),
        "--batch_size", "64",
        "--LCM_lr", "0.001",
        "--TLT_lr", "0.001",
        "--epochs", str(args.lcm_epochs),
        "--train_top_k", "200",
        "--top_k", "20",
        "--new_gen", "200",
        "--mask_whole_op_p", "0.0",
        "--mask_op_p", "0.0",
        "--disorder_p", "0.0",
        "--num", "10",
        "--max_step_size", "5",
        "--beams", "5",
        "--LCM_seeds", "1",
        "--LCM_input_dim", "128",
        "--LCM_output_dim", "128",
        "--LCM_concept_dim", "256",
        "--rl_search", "False",
        "--mode", "train_lcm",
        "--eval", "False"
    ]
    run(lcm_cmd)

    finetune_cmd = [
        py, os.path.join(cwd, "train_LCM.py"),
        "--task_name", args.task_name,
        "--gpu", str(args.gpu),
        "--seed", str(args.seed),
        "--batch_size", "64",
        "--LCM_lr", "0.001",
        "--TLT_lr", "0.001",
        "--epochs", str(args.finetune_epochs),
        "--train_top_k", "200",
        "--top_k", "20",
        "--new_gen", "200",
        "--mask_whole_op_p", "0.0",
        "--mask_op_p", "0.0",
        "--disorder_p", "0.0",
        "--num", "10",
        "--max_step_size", "5",
        "--beams", "5",
        "--LCM_seeds", "1",
        "--LCM_input_dim", "128",
        "--LCM_output_dim", "128",
        "--LCM_concept_dim", "256",
        "--rl_search", "False",
        "--mode", "finetune_tlt",
        "--eval", "False"
    ]
    run(finetune_cmd)

    rl_cmd = [
        py, os.path.join(cwd, "RL_search.py"),
        "--task_name", args.task_name,
        "--gpu", str(args.gpu),
        "--seed", str(args.seed),
        "--batch_size", "64",
        "--LCM_lr", "0.001",
        "--TLT_lr", "0.001",
        "--epoch", str(args.ppo_epochs),
        "--train_top_k", "200",
        "--top_k", "20",
        "--new_gen", "200",
        "--mask_whole_op_p", "0.0",
        "--mask_op_p", "0.0",
        "--disorder_p", "0.0",
        "--num", "10",
        "--max_step_size", "100",
        "--beams", "5",
        "--LCM_seeds", "1",
        "--LCM_input_dim", "128",
        "--LCM_output_dim", "128",
        "--LCM_concept_dim", "256",
        "--PPO_state_dim", "49",
        "--PPO_action_dim", "128",
        "--ppo_hidden_size", "256",
        "--lr_actor", "0.0003",
        "--lr_critic", "0.001",
        "--eps_clip", "0.2",
        "--gamma", "0.99",
        "--search_step", "1000",
        "--reward_tradeoff", "0.9",
        "--rl_search", "True",
        "--eval", "False"
    ]
    run(rl_cmd)

    print("\n>>> Pipeline finished for task:", args.task_name)


if __name__ == "__main__":
    main()
