# Fine-Tuning Experiment Report

## Results

The best baseline, TF-IDF with logistic regression, achieved a mean validation accuracy of 86.11% using 300 training examples, compared with 90.69% for full fine-tuning. On the test set, TF-IDF achieved 82.92% accuracy, while full fine-tuning achieved 90.42% accuracy and 90.33% macro F1.

## Where Fine-Tuning Helped

The learning curve shows that full fine-tuning performed better than both baselines across all three training sizes: 50, 100, and 300 examples. Its mean validation accuracy increased from 81.11% to 86.53% and then to 90.69%.

However, head-only fine-tuning did not consistently outperform TF-IDF. At 300 examples, head-only fine-tuning achieved 83.33%, compared with 86.11% for TF-IDF. This shows that using a pretrained model does not automatically guarantee better results.

## Possible Reasons

One possible reason is that full fine-tuning allows the pretrained model to adapt its language representations to the support ticket classification task. I investigated this by comparing head-only and full fine-tuning across the same training samples and validation rows.

Another reason is that the generated dataset contains repeated sentence patterns, which may benefit TF-IDF. I investigated this by evaluating the final model on 40 independently written messages.

I also examined the misclassified test messages and found that several contained vague wording without enough information to identify the correct category.

## Independently Written Messages

The final model achieved 75% accuracy and approximately 74% macro F1 on the 40 independently written messages. This was lower than its test accuracy of 90.42%.

The station category was particularly challenging, with a recall of 50%. These results suggest that the generated dataset may overestimate performance on unfamiliar customer messages.

## Recommendation

I recommend full fine-tuning as the better-performing approach for this dataset. However, I would initially use the model to suggest categories to support staff rather than automatically assign tickets.

If evaluation on real customer messages showed that TF-IDF achieved similar performance, I would reconsider this recommendation because TF-IDF requires fewer computational resources.

## Limitations

The training dataset contains synthetic messages rather than real customer support tickets. Some messages are ambiguous or contain multiple topics. Therefore, these results cannot establish how accurately the model would perform in a real production environment.