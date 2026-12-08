using System;
using System.Collections.Generic;
using NN.Eva.Models;
using NN.Eva.Services;

namespace NN.Eva.Core
{
    /// <summary>
    /// Splitting training into parts of iterations (iterationsToPause): after every part the network is tested
    /// and the progress is printed. The parts are only pauses: the trainer continues its training in the next part
    /// </summary>
    internal static class TrainingSchedule
    {
        /// <summary>
        /// iterationsToPause value meaning the whole training without pauses
        /// </summary>
        public const int WithoutPauses = -1;

        /// <summary>
        /// Checking the iterations of the training configuration and iterationsToPause
        /// </summary>
        /// <exception cref="ArgumentNullException">The configuration is null</exception>
        /// <exception cref="ArgumentOutOfRangeException">StartIteration is negative, EndIteration is not greater than StartIteration
        /// or iterationsToPause is neither positive nor -1</exception>
        public static void Validate(TrainingConfigurationLite trainingConfiguration, int iterationsToPause,
                                    string configurationParamName = "trainingConfiguration",
                                    string iterationsToPauseParamName = "iterationsToPause")
        {
            if (trainingConfiguration == null)
            {
                throw new ArgumentNullException(configurationParamName);
            }

            if (trainingConfiguration.StartIteration < 0)
            {
                throw new ArgumentOutOfRangeException(configurationParamName, trainingConfiguration.StartIteration,
                    "StartIteration must not be negative.");
            }

            if (trainingConfiguration.EndIteration <= trainingConfiguration.StartIteration)
            {
                throw new ArgumentOutOfRangeException(configurationParamName, trainingConfiguration.EndIteration,
                    $"EndIteration must be greater than StartIteration ({trainingConfiguration.StartIteration}).");
            }

            if (iterationsToPause != WithoutPauses && iterationsToPause <= 0)
            {
                throw new ArgumentOutOfRangeException(iterationsToPauseParamName, iterationsToPause,
                    "iterationsToPause must be positive or -1 (the whole training without pauses).");
            }
        }

        /// <summary>
        /// Parts of iterations [Start, End) from startIteration to endIteration:
        /// every part has iterationsToPause iterations, the last one - the rest
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The same as in Validate</exception>
        public static List<(int Start, int End)> Split(int startIteration, int endIteration, int iterationsToPause)
        {
            Validate(new TrainingConfigurationLite { StartIteration = startIteration, EndIteration = endIteration }, iterationsToPause);

            int partSize = iterationsToPause == WithoutPauses ? endIteration - startIteration : iterationsToPause;

            var parts = new List<(int Start, int End)>();

            // The next part starts where the previous one ended (no int overflow near int.MaxValue):
            for (int partStart = startIteration; partStart < endIteration; partStart = parts[parts.Count - 1].End)
            {
                int partEnd = endIteration - partStart > partSize ? partStart + partSize : endIteration;
                parts.Add((partStart, partEnd));
            }

            return parts;
        }

        /// <summary>
        /// Configurations of the parts of the whole training: copies of it with all settings (see TrainingConfiguration.ForPart),
        /// the learning rate decreases from the start of the whole training. Before, NetworksTeacher and RLManager
        /// built the parts each in its own way
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The same as in Validate</exception>
        public static List<TrainingConfiguration> CreateParts(TrainingConfiguration wholeTraining, int iterationsToPause)
        {
            var parts = new List<TrainingConfiguration>();

            foreach (var part in Split(wholeTraining.StartIteration, wholeTraining.EndIteration, iterationsToPause))
            {
                parts.Add(wholeTraining.ForPart(part.Start, part.End));
            }

            Logger.Info("Train sub-configuration objects created!");

            return parts;
        }
    }
}
