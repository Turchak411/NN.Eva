using System.Collections.Generic;

namespace NN.Eva.Models.RL
{
    /// <summary>
    /// Settings and history of an agent that is trained by ServiceEvaRL.TrainingTick.
    /// The agent is not Q-learning: there is no discount γ, no TD target r + γ·max Q(s′, a′), no target network
    /// and no replay buffer. It is re-trained only on the signal of a failure (the environment equal to FailureEnvironment):
    /// the Q-value of the chosen action of the last MainTailMaxLength steps is changed by NegativePrice,
    /// of the FantomTailMaxLength steps before them - by PositivePrice, both clipped to [0, 1];
    /// a success does not start a re-training. See docs/RL.md
    /// </summary>
    public class RLConfigModelTraining : RLConfigModel
    {
        /// <summary>
        /// Probability of a random action instead of the best one (ε of the ε-greedy choice), from 0 to 1
        /// </summary>
        public double GreedyChance { get; set; }

        /// <summary>
        /// Change of the Q-value of the chosen action of the steps of FantomTail at a failure: the steps long before the failure
        /// are taken as good ones
        /// </summary>
        public double PositivePrice { get; set; } = 0.1;

        /// <summary>
        /// Change of the Q-value of the chosen action of the steps of MainTail at a failure: the last steps are taken as its cause
        /// </summary>
        public double NegativePrice { get; set; } = -0.1;

        /// <summary>
        /// Number of the last steps before a failure that are punished by NegativePrice
        /// </summary>
        public int MainTailMaxLength { get; set; }

        /// <summary>
        /// Last steps of the agent since the previous failure (at most MainTailMaxLength of them after a re-training;
        /// between the failures up to MainTailMaxLength + max(64, MainTailMaxLength): the older steps go to FantomTail in batches)
        /// </summary>
        public List<RLTail> MainTail { get; set; } = new List<RLTail>();

        /// <summary>
        /// Number of the steps before MainTail that are rewarded by PositivePrice at a failure
        /// </summary>
        public int FantomTailMaxLength { get; set; }

        /// <summary>
        /// Steps before MainTail since the previous failure (at most FantomTailMaxLength of them)
        /// </summary>
        public List<RLTail> FantomTail { get; set; } = new List<RLTail>();

        public RLConfigModelTraining() { }

        public RLConfigModelTraining(RLConfigModel RLConfigModel)
        {
            ActionsCount = RLConfigModel.ActionsCount;
        }
    }
}
