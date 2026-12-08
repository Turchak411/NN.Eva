namespace NN.Eva.Models
{
    /// <summary>
    /// Progress of training, reported every TrainingConfiguration.ProgressReportInterval iterations
    /// to TrainingConfiguration.Progress (or printed to the console if it is null)
    /// </summary>
    public sealed class TrainingProgress
    {
        internal TrainingProgress(TrainingAlgorithmType algorithm, int iteration, double error)
        {
            Algorithm = algorithm;
            Iteration = iteration;
            Error = error;
        }

        /// <summary>
        /// Training algorithm
        /// </summary>
        public TrainingAlgorithmType Algorithm { get; }

        /// <summary>
        /// Number of the finished iteration: from StartIteration to EndIteration − 1
        /// (for the genetic algorithm an iteration is a generation)
        /// </summary>
        public int Iteration { get; }

        /// <summary>
        /// Error of the iteration: the mean over the training examples of ½·Σ(right answer − output)².
        /// BProp and RProp - the error of every example before the weights are changed by it;
        /// the genetic algorithm - the error of the best chromosome of the generation
        /// </summary>
        public double Error { get; }

        public override string ToString()
        {
            return $"Iteration: {Iteration}\t Error: {Error}";
        }
    }
}
