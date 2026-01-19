
import json
import numpy as np
import pandas as pd

path = "results/ICLR 2025/strong_grading_critic_handcraft_features/table_generated"

n_folds = 3

df = pd.read_csv("iclr25_papers_strong.csv")


def compute_mean_score_paper(score_dict):
    scores = []
    for key in score_dict:
        if type(score_dict[key]) in [int, float]:
            scores.append(score_dict[key])
    return np.mean(scores)
    



for cat in ["train", "test"]:

    all_n_decisions_changed = []
    all_n_accept_to_reject = []
    all_n_reject_to_accept = []
    all_n_correct_changes = []
    all_n_unchanged = []
    all_n_skipped = []
    all_n_og_accepted = []
    all_n_og_rejected = []
    all_n_final_accepted = []
    all_n_final_rejected = []
    all_scores_reviewer_accepted = []
    all_scores_reviewer_rejected = []
    all_scores_critic_accepted = []
    all_scores_critic_rejected = []
    all_scores_reviewer = {"accepted": [], "rejected": []}
    all_scores_critic = {"accepted": [], "rejected": []}
    all_true_decisions_reviewer = {"accepted": [], "rejected": []}
    all_true_decisions_critic = {"accepted": [], "rejected": []}

    for fold in range(n_folds):

        n_decisions_changed = 0
        n_accept_to_reject = 0
        n_reject_to_accept = 0
        n_correct_changes = 0
        n_unchanged = 0
        n_skipped = 0
        n_og_accepted = 0
        n_og_rejected = 0
        n_final_accepted = 0
        n_final_rejected = 0
        scores_reviewer_accepted = []
        scores_reviewer_rejected = []
        scores_critic_accepted = []
        scores_critic_rejected = []
        scores_reviewer = {"accepted": [], "rejected": []}
        scores_critic = {"accepted": [], "rejected": []}
        true_decisions_reviewer = {"accepted": [], "rejected": []}
        true_decisions_critic = {"accepted": [], "rejected": []}

        with open(f"{path}_{cat}/table_generated_{cat}_{fold}_reviewer.json", "r") as f:
            reviewer_scores = json.load(f)
        with open(f"{path}_{cat}/table_generated_{cat}_{fold}_critic.json", "r") as f:
            critic_scores = json.load(f)
        
        for paper_id in reviewer_scores:
            reviewer_decision = reviewer_scores[paper_id]["decision"]
            true_decision = df[df["id"] == paper_id]["decision"].values[0]
            if paper_id not in critic_scores:
                n_skipped += 1
                continue
            critic_decision = critic_scores[paper_id]["decision"]
            if reviewer_decision != critic_decision:
                n_decisions_changed += 1
                if reviewer_decision == "accepted" and critic_decision == "rejected":
                    n_accept_to_reject += 1

                    mean_score_reviewer = compute_mean_score_paper(reviewer_scores[paper_id])
                    mean_score_critic = compute_mean_score_paper(critic_scores[paper_id])
                    scores_reviewer_accepted.append(mean_score_reviewer)
                    scores_critic_rejected.append(mean_score_critic)

                    if df[df["id"] == paper_id]["decision"].values[0] == "rejected":
                        n_correct_changes += 1

                elif reviewer_decision == "rejected" and critic_decision == "accepted":
                    n_reject_to_accept += 1

                    mean_score_reviewer = compute_mean_score_paper(reviewer_scores[paper_id])
                    mean_score_critic = compute_mean_score_paper(critic_scores[paper_id])
                    scores_reviewer_rejected.append(mean_score_reviewer)
                    scores_critic_accepted.append(mean_score_critic)
                
                    if df[df["id"] == paper_id]["decision"].values[0] == "accepted":
                        n_correct_changes += 1
            else:
                n_unchanged += 1

            if reviewer_decision == "accepted":
                n_og_accepted += 1
                scores_reviewer["accepted"].append(compute_mean_score_paper(reviewer_scores[paper_id]))
            else:
                n_og_rejected += 1
                scores_reviewer["rejected"].append(compute_mean_score_paper(reviewer_scores[paper_id]))
            if critic_decision == "accepted":
                n_final_accepted += 1
                scores_critic["accepted"].append(compute_mean_score_paper(critic_scores[paper_id]))
            else:
                n_final_rejected += 1
                scores_critic["rejected"].append(compute_mean_score_paper(critic_scores[paper_id]))
            
            if true_decision == "accepted":
                true_decisions_reviewer["accepted"].append(compute_mean_score_paper(reviewer_scores[paper_id]))
                true_decisions_critic["accepted"].append(compute_mean_score_paper(critic_scores[paper_id]))
            else:
                true_decisions_reviewer["rejected"].append(compute_mean_score_paper(reviewer_scores[paper_id]))
                true_decisions_critic["rejected"].append(compute_mean_score_paper(critic_scores[paper_id]))

        
        print("---"*20)
        print(f"Fold {fold} - {cat} set")
        print(f"n_skipped: {n_skipped}")
        print(f"n_decisions_changed: {n_decisions_changed}")
        print(f"    n_accept_to_reject: {n_accept_to_reject}")
        print(f"        mean accept: {np.mean(scores_reviewer_accepted):.3f} --> mean reject: {np.mean(scores_critic_rejected):.3f}")
        print(f"    n_reject_to_accept: {n_reject_to_accept}")
        print(f"        mean reject: {np.mean(scores_reviewer_rejected):.3f} --> mean accept: {np.mean(scores_critic_accepted):.3f}")
        print(f"n_correct_changes: {n_correct_changes}")
        print(f"n_unchanged: {n_unchanged}")
        print(f"Original decisions: n_accepted: {n_og_accepted}, n_rejected: {n_og_rejected}")
        print(f"Final decisions: n_accepted: {n_final_accepted}, n_rejected: {n_final_rejected}")
        print(f"Mean reviewer scores: accepted: {np.mean(scores_reviewer['accepted']):.3f}, rejected: {np.mean(scores_reviewer['rejected']):.3f}")
        print(f"Mean critic scores: accepted: {np.mean(scores_critic['accepted']):.3f}, rejected: {np.mean(scores_critic['rejected']):.3f}")
        print(f"True decisions - Mean reviewer scores: accepted: {np.mean(true_decisions_reviewer['accepted']):.3f}, rejected: {np.mean(true_decisions_reviewer['rejected']):.3f}")
        print(f"True decisions - Mean critic scores: accepted: {np.mean(true_decisions_critic['accepted']):.3f}, rejected: {np.mean(true_decisions_critic['rejected']):.3f}")
        print("\n\n")

        all_n_decisions_changed.append(n_decisions_changed)
        all_n_accept_to_reject.append(n_accept_to_reject)
        all_n_reject_to_accept.append(n_reject_to_accept)
        all_n_correct_changes.append(n_correct_changes)
        all_n_unchanged.append(n_unchanged)
        all_n_skipped.append(n_skipped)
        all_n_og_accepted.append(n_og_accepted)
        all_n_og_rejected.append(n_og_rejected)
        all_n_final_accepted.append(n_final_accepted)
        all_n_final_rejected.append(n_final_rejected)
        all_scores_reviewer_accepted.extend(scores_reviewer_accepted)
        all_scores_reviewer_rejected.extend(scores_reviewer_rejected)
        all_scores_critic_accepted.extend(scores_critic_accepted)
        all_scores_critic_rejected.extend(scores_critic_rejected)
        all_scores_reviewer["accepted"].extend(scores_reviewer["accepted"])
        all_scores_reviewer["rejected"].extend(scores_reviewer["rejected"])
        all_scores_critic["accepted"].extend(scores_critic["accepted"])
        all_scores_critic["rejected"].extend(scores_critic["rejected"])
        all_true_decisions_reviewer["accepted"].extend(true_decisions_reviewer["accepted"])
        all_true_decisions_reviewer["rejected"].extend(true_decisions_reviewer["rejected"])
        all_true_decisions_critic["accepted"].extend(true_decisions_critic["accepted"])
        all_true_decisions_critic["rejected"].extend(true_decisions_critic["rejected"])

    print("==="*20)
    print(f"Overall averaged results across all folds for {cat} set:")
    # print(f"Avg n_skipped: {np.mean(all_n_skipped):.3f}")
    print(f"Avg n_decisions_changed: {np.mean(all_n_decisions_changed):.3f}")
    print(f"    Avg n_accept_to_reject: {np.mean(all_n_accept_to_reject):.3f}")
    print(f"        avg mean accept score: {np.mean(all_scores_reviewer_accepted):.3f} --> avg mean reject score: {np.mean(all_scores_critic_rejected):.3f}")
    print(f"    Avg n_reject_to_accept: {np.mean(all_n_reject_to_accept):.3f}")
    print(f"        avg mean reject score: {np.mean(all_scores_reviewer_rejected):.3f} --> avg mean accept score: {np.mean(all_scores_critic_accepted):.3f}")
    print(f"Avg n_correct_changes: {np.mean(all_n_correct_changes):.3f}")
    print(f"Avg n_unchanged: {np.mean(all_n_unchanged):.3f}")
    print(f"Avg Original decisions: n_accepted: {np.mean(all_n_og_accepted):.3f}, n_rejected: {np.mean(all_n_og_rejected):.3f}")
    print(f"Avg Final decisions: n_accepted: {np.mean(all_n_final_accepted):.3f}, n_rejected: {np.mean(all_n_final_rejected):.3f}")
    print(f"Mean reviewer scores: accepted: {np.mean(all_scores_reviewer['accepted']):.3f}, rejected: {np.mean(all_scores_reviewer['rejected']):.3f}")
    print(f"Mean critic scores: accepted: {np.mean(all_scores_critic['accepted']):.3f}, rejected: {np.mean(all_scores_critic['rejected']):.3f}")
    print(f"True decisions - Mean reviewer scores: accepted: {np.mean(all_true_decisions_reviewer['accepted']):.3f}, rejected: {np.mean(all_true_decisions_reviewer['rejected']):.3f}")
    print(f"True decisions - Mean critic scores: accepted: {np.mean(all_true_decisions_critic['accepted']):.3f}, rejected: {np.mean(all_true_decisions_critic['rejected']):.3f}")
    print("\n\n")













