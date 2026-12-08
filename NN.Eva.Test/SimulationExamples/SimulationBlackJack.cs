using NN.Eva.Models;
using NN.Eva.Models.RL;
using NN.Eva.RL;
using System;
using System.IO;

namespace NN.Eva.Test.SimulationExamples
{
    /// <summary>
    /// Example of the RL agent: a simplified BlackJack. The agent sees the sum of its cards and decides
    /// to grab another card or to stop. A sum of 21 after a card or a stop with a sum of 16 or more is a win;
    /// a sum over 21 or a stop below 16 is a failure. The agent is re-trained only on failures (see docs/RL.md):
    /// the last step before a failure is punished, the steps before it are rewarded.
    /// Before, a won game was not reset (the next card was almost always a bust), every stop - also a win - was a failure,
    /// the sums were compared as (int)(x * 100) of doubles, and the training never ended
    /// </summary>
    public static class SimulationBlackJack
    {
        /// <summary>
        /// Points of the cards of the deck (a card is drawn with replacement)
        /// </summary>
        private static readonly int[] Deck =
        {
            2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
            8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 11, 11, 11, 11
        };

        private const int BlackJack = 21;

        /// <summary>
        /// A stop with this sum or more is a win
        /// </summary>
        private const int GoodStopSum = 16;

        /// <summary>
        /// The environment is the sum divided by this value: the input of the network is in [0, 1]
        /// </summary>
        private const double SumScale = BlackJack;

        private const int GrabAction = 0;

        private const int StopAction = 1;

        /// <summary>
        /// Q-values of the rule "grab below 16" for the comparison with the agent
        /// </summary>
        private static readonly double[] RuleGrab = { 1.0, 0.0 };

        private static readonly double[] RuleStop = { 0.0, 1.0 };

        /// <summary>
        /// Environment of a failure: no sum of cards is negative, so it is never taken for a game state
        /// </summary>
        private static readonly double[] FailureEnvironment = { -1 };

        private const string MemoryFolder = "MemoryBlackJack";

        private static readonly NetworkStructure AgentStructure = new NetworkStructure
        {
            // The agent gets the environment (the sum) and the action (one-hot), the network answers the Q-value of the action:
            InputVectorLength = 1 + 2,
            NeuronsByLayers = new[] { 4, 1 }
        };

        /// <summary>
        /// Training the agent from a clear memory, then playing with the trained agent without exploration
        /// </summary>
        /// <returns>The agent is created</returns>
        public static bool Run(int trainingGamesCount = 3000, int testGamesCount = 1000, int seed = 1)
        {
            if (!StartTraining(trainingGamesCount, seed))
            {
                return false;
            }

            Start(testGamesCount, seed + 1);
            return true;
        }

        /// <summary>
        /// Training a new agent in "MemoryBlackJack" for the number of games
        /// </summary>
        /// <returns>The agent is created</returns>
        public static bool StartTraining(int gamesCount = 3000, int seed = 1)
        {
            // Every run trains a new agent, so the results of runs with the same seed can be compared:
            if (Directory.Exists(MemoryFolder))
            {
                Directory.Delete(MemoryFolder, true);
            }

            var configModel = new RLConfigModelTraining
            {
                ActionsCount = 2,
                GreedyChance = 0.1,
                PositivePrice = 0.3,
                NegativePrice = -0.3,
                MainTailMaxLength = 1,
                FantomTailMaxLength = 10
            };

            var trainConfig = new TrainingConfigurationLite
            {
                EndIteration = 100,
                MemoryFolder = MemoryFolder
            };

            var agent = new ServiceEvaRL();

            if (!agent.CreateAgent(configModel, AgentStructure, trainConfig))
            {
                Console.WriteLine("The agent is not created: see the log.");
                return false;
            }

            var random = new Random(seed);
            int winsCount = 0;

            for (int game = 1; game <= gamesCount; game++)
            {
                if (PlayGame(state => agent.TrainingTick(state), random, onFailure: state => agent.TrainingTick(state)))
                {
                    winsCount++;
                }

                if (game % 500 == 0)
                {
                    Console.WriteLine("Training: {0} games, winrate {1:f1}%", game, 100.0 * winsCount / game);
                }
            }

            return true;
        }

        /// <summary>
        /// Playing with the trained agent from "MemoryBlackJack": the best action, no exploration and no training
        /// </summary>
        public static void Start(int gamesCount = 1000, int seed = 2)
        {
            var agent = new ServiceEvaRL();

            if (!agent.CreateAgent(new RLConfigModel { ActionsCount = 2 }, AgentStructure, MemoryFolder))
            {
                Console.WriteLine("The agent is not created: see the log.");
                return;
            }

            var random = new Random(seed);
            int winsCount = 0;

            for (int game = 0; game < gamesCount; game++)
            {
                if (PlayGame(state => agent.UseAgent(state), random, onFailure: null))
                {
                    winsCount++;
                }
            }

            Console.WriteLine("Trained agent: {0} games, winrate {1:f1}%", gamesCount, 100.0 * winsCount / gamesCount);

            // The same games with the rule "grab below 16": the agent learns only from failures and never from wins
            // (see docs/RL.md), so it is worth comparing with a simple rule
            var ruleRandom = new Random(seed);
            int ruleWinsCount = 0;

            for (int game = 0; game < gamesCount; game++)
            {
                if (PlayGame(state => state.CurrentEnvironment[0] * SumScale < GoodStopSum - 0.5 ? RuleGrab : RuleStop,
                             ruleRandom, onFailure: null))
                {
                    ruleWinsCount++;
                }
            }

            Console.WriteLine("Rule \"grab below {0}\": {1} games, winrate {2:f1}%", GoodStopSum, gamesCount, 100.0 * ruleWinsCount / gamesCount);

            // The learned policy: the decision of the agent for every sum
            for (int sum = 0; sum < BlackJack; sum++)
            {
                double[] qValues = agent.UseAgent(new RLWorkingModel { CurrentEnvironment = new[] { sum / SumScale } });
                Console.WriteLine("Sum {0,2}: {1} (Q grab {2:f3}, Q stop {3:f3})", sum,
                                  qValues[GrabAction] >= qValues[StopAction] ? "grab" : "stop", qValues[GrabAction], qValues[StopAction]);
            }
        }

        /// <summary>
        /// One game from the sum 0
        /// </summary>
        /// <param name="askAgent">Q-values of the actions in the state</param>
        /// <param name="onFailure">Tells the agent about a failure (the failure environment); null - the agent is not trained</param>
        /// <returns>The game is won</returns>
        private static bool PlayGame(Func<RLWorkingModel, double[]> askAgent, Random random, Action<RLWorkingModel>? onFailure)
        {
            // The sum is kept in integer points: before, doubles were compared as (int)(x * 100)
            int sum = 0;

            while (true)
            {
                double[] qValues = askAgent(new RLWorkingModel
                {
                    CurrentEnvironment = new[] { sum / SumScale },
                    FailureEnvironment = FailureEnvironment
                });

                // The agent takes the action with the greatest value (during the training it is the action chosen ε-greedy):
                int action = qValues[GrabAction] >= qValues[StopAction] ? GrabAction : StopAction;

                if (action == GrabAction)
                {
                    sum += Deck[random.Next(Deck.Length)];

                    if (sum == BlackJack)
                    {
                        return true;
                    }

                    if (sum < BlackJack)
                    {
                        continue;
                    }
                }
                else if (sum >= GoodStopSum)
                {
                    return true;
                }

                // A lost game - a bust or a stop below 16 - is the failure of the agent: it is re-trained (TrainingTick returns null).
                // A won game is not reported: the agent learns only from failures (before, every stop, also a won one, was a failure)
                onFailure?.Invoke(new RLWorkingModel { CurrentEnvironment = FailureEnvironment, FailureEnvironment = FailureEnvironment });
                return false;
            }
        }
    }
}
