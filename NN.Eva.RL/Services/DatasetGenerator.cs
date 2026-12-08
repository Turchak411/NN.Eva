using NN.Eva.Models.RL;
using System;
using System.Linq;
using System.Collections.Generic;

namespace NN.Eva.RL.Services
{
    /// <summary>
    /// Datasets of the re-training of an agent from its history. Will be internal in 2.0
    /// </summary>
    [Obsolete("DatasetGenerator will be internal in 2.0: ServiceEvaRL.TrainingTick re-trains the agent on its history itself. See docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
    public class DatasetGenerator
    {
        /// <summary>
        /// Creating input sets by agents actions tail
        /// </summary>
        /// <param name="tail"></param>
        /// <returns></returns>
        public List<double[]> CreateInputSets(List<RLTail> tail)
        {
            List<double[]> inputSets = new List<double[]>();

            for (int i = 0; i < tail.Count; i++)
            {
                for(int k = 0; k < tail[i].QValues.Length; k++)
                {
                    double[] actionsVectors = new double[tail[i].QValues.Length];
                    actionsVectors[k] = 1;
                    inputSets.Add(tail[i].Environment.Concat(actionsVectors).ToArray());
                }
            }

            return inputSets;
        }

        /// <summary>
        /// Creating output sets by agents actions tail
        /// </summary>
        /// <param name="tail"></param>
        /// <returns></returns>
        public List<double[]> CreateOutputSets(List<RLTail> tail)
        {
            List<double[]> outputSets = new List<double[]>();

            for (int i = 0; i < tail.Count; i++)
            {
                for (int k = 0; k < tail[i].QValues.Length; k++)
                {
                    outputSets.Add(new double[1] { tail[i].QValues[k] });
                }
            }

            return outputSets;
        }
    }
}
