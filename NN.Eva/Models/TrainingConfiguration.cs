using System;
using System.Threading;

namespace NN.Eva.Models
{
    public class TrainingConfiguration : TrainingConfigurationLite
    {
        /// <summary>
        /// Training algorithm type
        /// </summary>
        public TrainingAlgorithmType TrainingAlgorithmType { get; set; }

        /// <summary>
        /// Filepath to input dataset
        /// </summary>
        public string InputDatasetFilename { get; set; }

        /// <summary>
        /// Filepath to output dataset
        /// </summary>
        public string OutputDatasetFilename { get; set; }

        /// <summary>
        /// Separator of columns in the dataset files.
        /// Default - null: one or more spaces or tabs.
        /// For CSV files set ',' (numbers must use a decimal point) or ';' (a decimal point or comma).
        /// In every format empty lines and lines starting with '#' are skipped
        /// </summary>
        /// <exception cref="ArgumentException">The character can be a part of a number</exception>
        public char? DatasetColumnSeparator
        {
            get
            {
                return datasetColumnSeparator;
            }
            set
            {
                DatasetFormat.CheckColumnSeparator(value);
                datasetColumnSeparator = value;
            }
        }

        private char? datasetColumnSeparator;

        /// <summary>
        /// Whether the first line of the dataset files (after empty lines and comments) is a header with column names.
        /// Default - false
        /// </summary>
        public bool DatasetHasHeader { get; set; }

        /// <summary>
        /// Training set size percent
        /// Default - 0%
        /// </summary>
        public int ValidationSetSize
        {
            get
            {
                return validationSetSize;
            }
            set
            {
                if (value < 0 || value > 100)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), "Value can't be below 0 or above 100!");
                }

                validationSetSize = value;
            }
        }

        private int validationSetSize = 0;

        /// <summary>
        /// Seed of the random split into training and validation sets.
        /// Default - null: a new random split on every training;
        /// set a value to get the same split on every run (reproducible results)
        /// </summary>
        public int? ValidationSplitSeed { get; set; }

        /// <summary>
        /// BProp learning rate at the beginning of the training. Default - 0.01 (as before)
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Not a positive finite number</exception>
        public double LearningRate
        {
            get
            {
                return learningRate;
            }
            set
            {
                if (!(value > 0) || double.IsInfinity(value))
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "LearningRate must be a positive finite number.");
                }

                learningRate = value;
            }
        }

        private double learningRate = 0.01;

        /// <summary>
        /// Number of BProp iterations after which the learning rate is 10 times lower:
        /// rate = LearningRate · 0.1^(k / LearningRateDecayIterations), where k is the number of iterations
        /// from StartIteration of this training (before, from iteration 0, so training from StartIteration = 400000
        /// started with the rate 2·10⁻⁵). Default - 150000 (as before); 0 - the rate does not decrease
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Negative value</exception>
        public int LearningRateDecayIterations
        {
            get
            {
                return learningRateDecayIterations;
            }
            set
            {
                if (value < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "LearningRateDecayIterations must not be negative.");
                }

                learningRateDecayIterations = value;
            }
        }

        private int learningRateDecayIterations = 150000;

        /// <summary>
        /// Whether BProp takes the training examples in a new random order on every iteration (epoch).
        /// Default - false: the order of the dataset (as before)
        /// </summary>
        public bool ShuffleTrainingSets { get; set; }

        /// <summary>
        /// Seed of the order of the training examples (ShuffleTrainingSets).
        /// Default - null: a new random order on every training; set a value to get reproducible results.
        /// The order of an iteration depends only on the seed and the iteration number,
        /// so training split into parts (iterationsToPause) gives the same result as without pauses
        /// </summary>
        public int? ShuffleSeed { get; set; }

        /// <summary>
        /// How often the progress of training (iteration and error) is reported: every N iterations and on the last one.
        /// Default - 100; 0 - not reported. Before, RProp and the genetic algorithm printed every iteration,
        /// ParallelRProp - every 500, BProp did not report
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">Negative value</exception>
        public int ProgressReportInterval
        {
            get
            {
                return progressReportInterval;
            }
            set
            {
                if (value < 0)
                {
                    throw new ArgumentOutOfRangeException(nameof(value), value, "ProgressReportInterval must not be negative.");
                }

                progressReportInterval = value;
            }
        }

        private int progressReportInterval = 100;

        /// <summary>
        /// Receiver of the progress of training (see ProgressReportInterval). Default - null: the progress is printed to the console.
        /// It is called from the training thread; System.Progress&lt;T&gt; passes the reports to the thread it was created in
        /// </summary>
        public IProgress<TrainingProgress> Progress { get; set; }

        /// <summary>
        /// Cancellation of the training. It is checked before every iteration (generation) of every algorithm:
        /// the training stops with OperationCanceledException. The part being trained is not saved:
        /// memory.txt and the network of Handle stay after the last finished part (iterationsToPause).
        /// Default - none: the training can't be canceled (as before). To keep the calling thread free,
        /// run ServiceEvaNN.Train in Task.Run
        /// </summary>
        public CancellationToken CancellationToken { get; set; }

        /// <summary>
        /// Settings of the genetic algorithm (TrainingAlgorithmType.GeneticAlg)
        /// </summary>
        /// <exception cref="ArgumentNullException">Null value</exception>
        public GeneticAlgorithmSettings GeneticAlgorithmSettings
        {
            get
            {
                return geneticAlgorithmSettings;
            }
            set
            {
                geneticAlgorithmSettings = value ?? throw new ArgumentNullException(nameof(value));
            }
        }

        private GeneticAlgorithmSettings geneticAlgorithmSettings = new GeneticAlgorithmSettings();

        /// <summary>
        /// StartIteration of the whole training when this configuration is one part of it (iterationsToPause):
        /// the learning rate decreases from the start of the whole training, not of the part. Null - StartIteration
        /// </summary>
        internal int? ScheduleStartIteration { get; set; }

        /// <summary>
        /// Copy of the configuration for one part of the training
        /// </summary>
        internal TrainingConfiguration ForPart(int startIteration, int endIteration)
        {
            var part = (TrainingConfiguration)MemberwiseClone();

            part.StartIteration = startIteration;
            part.EndIteration = endIteration;
            part.ScheduleStartIteration = ScheduleStartIteration ?? StartIteration;

            return part;
        }
    }
}
