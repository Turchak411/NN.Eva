using System;
using NN.Eva.Models;

namespace NN.Eva.Services
{
    /// <summary>
    /// Reports the progress of training every ProgressReportInterval iterations and on the last iteration:
    /// to TrainingConfiguration.Progress or, if it is null, to the console.
    /// Before, RProp and the genetic algorithm printed every iteration, ParallelRProp - every 500
    /// </summary>
    internal sealed class TrainingProgressReporter
    {
        private readonly TrainingAlgorithmType _algorithm;

        private readonly int _interval;

        private readonly int _lastIteration;

        private readonly IProgress<TrainingProgress> _progress;

        internal TrainingProgressReporter(TrainingAlgorithmType algorithm, int interval, int lastIteration, IProgress<TrainingProgress> progress)
        {
            _algorithm = algorithm;
            _interval = interval;
            _lastIteration = lastIteration;
            _progress = progress;
        }

        internal TrainingProgressReporter(TrainingConfiguration trainingConfiguration)
            : this(trainingConfiguration.TrainingAlgorithmType,
                   trainingConfiguration.ProgressReportInterval,
                   trainingConfiguration.EndIteration - 1,
                   trainingConfiguration.Progress) { }

        /// <summary>
        /// Whether the iteration is reported: the caller can skip calculating the error of other iterations
        /// </summary>
        internal bool IsDue(int iteration)
        {
            return _interval > 0 && ((iteration + 1) % _interval == 0 || iteration == _lastIteration);
        }

        internal void Report(int iteration, double error)
        {
            if (!IsDue(iteration))
            {
                return;
            }

            var progress = new TrainingProgress(_algorithm, iteration, error);

            if (_progress != null)
            {
                _progress.Report(progress);
            }
            else
            {
                Logger.Info(progress.ToString());
            }
        }
    }
}
