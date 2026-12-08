using System;
using NN.Eva.Test.SimulationExamples;

namespace NN.Eva.Test
{
    internal static class Program
    {
        /// <param name="args">"nn" (default) - the example of the feed-forward network (forecasting a series);
        /// "rl" - the example of the RL agent (BlackJack)</param>
        /// <returns>0 - the example has run; 1 - an unknown example or the network is not created</returns>
        static int Main(string[] args)
        {
            string example = args.Length > 0 ? args[0] : "nn";
            bool isDone;

            // The datasets, the memory and the logs of the examples are written next to the program: "dotnet run" from
            // the root of the repository does not leave them in the repository
            Environment.CurrentDirectory = AppContext.BaseDirectory;

            // Before, the RL example was not called, and the example of the network needed datasets that are not in the repository
            switch (example)
            {
                case "nn":
                    isDone = SimulationForecast.Run();
                    break;
                case "rl":
                    isDone = SimulationBlackJack.Run();
                    break;
                default:
                    Console.WriteLine("Usage: NN.Eva.Test [nn|rl]");
                    return 1;
            }

            // Before, "Done!" and Console.ReadKey() were called twice; ReadKey failed without a console (CI, redirected input)
            Console.WriteLine("Done!");
            return isDone ? 0 : 1;
        }
    }
}
