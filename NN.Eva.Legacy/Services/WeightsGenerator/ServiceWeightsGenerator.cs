using System;
using System.Globalization;
using System.Collections.Generic;
using NN.Eva.Models;

namespace NN.Eva.Services.WeightsGenerator
{
    public class ServiceWeightsGenerator
    {
        /// <summary>
        /// Generating the clear memory to "memoryClear.txt" in the current folder;
        /// the network structure is read from the console
        /// </summary>
        [Obsolete("Reads the network structure from the console: in a service it hangs or fails when there is no console input. The library no longer uses it. Use GenerateMemory(dataPath, inputVectorLength, netScheme). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void GenerateMemory()
        {
            Generator generator = new Generator();

            Console.Write("Input input-vector length: ");
            int inputVectorLength = Convert.ToInt32(Console.ReadLine(), CultureInfo.CurrentCulture);

            int[] netScheme = InputNetScheme();

            generator.GenerateMemory(inputVectorLength, netScheme, "memoryClear.txt");

            Console.WriteLine("Memory generated!");
        }

        /// <summary>
        /// Generating the clear memory; the network structure is read from the console
        /// </summary>
        [Obsolete("Reads the network structure from the console: in a service it hangs or fails when there is no console input. The library no longer uses it (before, the memory folder was prepared with it when no network structure was passed). Use GenerateMemory(dataPath, inputVectorLength, netScheme). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void GenerateMemory(string dataPath)
        {
            Generator generator = new Generator();

            Console.Write("Input input-vector length: ");
            int inputVectorLength = Convert.ToInt32(Console.ReadLine(), CultureInfo.CurrentCulture);

            int[] netScheme = InputNetScheme();

            generator.GenerateMemory(inputVectorLength, netScheme, dataPath);

            Console.WriteLine("Memory generated!");
        }

        public void GenerateMemory(string dataPath, int inputVectorLength, int[] netScheme)
        {
            Generator generator = new Generator();
            generator.GenerateMemory(inputVectorLength, netScheme, dataPath);

            Logger.Info("Memory generated!");
        }

        /// <summary>
        /// Generating the clear memory of the network with 3 inputs and layers of 2 and 2 neurons
        /// (before, it printed a prompt for the input vector length, but did not read it)
        /// </summary>
        [Obsolete("The library does not use it, and the structure 3 - 2 - 2 suits no network in particular. Use GenerateMemory(dataPath, inputVectorLength, netScheme). Will be removed in 2.0, see docs/MIGRATION.md in https://github.com/Turchak411/NN.Eva")]
        public void GenerateDefaultMemory(string dataPath)
        {
            Generator generator = new Generator();

            int inputVectorLength = 3;

            int[] netScheme = new int[2] { 2, 2 };

            generator.GenerateMemory(inputVectorLength, netScheme, dataPath);

            Logger.Info("Memory generated!");
        }

        private static int[] InputNetScheme()
        {
            Console.WriteLine("Input net scheme");
            Console.WriteLine("Example for 3 in input layer, 4 in hidden and 2 in out: \"3 4 2\"");
            // Before, NullReferenceException when the console input is closed (a service, redirected input):
            string netSchemeLine = Console.ReadLine() ?? throw new InvalidOperationException("The network scheme is not entered: the console input is closed.");
            string[] netSchemeText = netSchemeLine.Split(' ');
            int[] netScheme = new Int32[netSchemeText.Length];
            for (int i = 0; i < netSchemeText.Length; i++)
            {
                netScheme[i] = Convert.ToInt32(netSchemeText[i], CultureInfo.CurrentCulture);
            }

            return netScheme;
        }

        public List<double> GenerateMemoryWeights(NetworkStructure networkStructure, Random rnd)
        {
            Generator generator = new Generator();
            return generator.GenerateWeightsVector(networkStructure, rnd);
        }

        public List<double> GenerateEmptyMemoryWeights(NetworkStructure networkStructure)
        {
            Generator generator = new Generator();
            return generator.GenerateEmptyWeightsVector(networkStructure);
        }
    }
}
