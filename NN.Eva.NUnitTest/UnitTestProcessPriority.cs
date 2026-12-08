using System.Diagnostics;
using NN.Eva.Models;
using NN.Eva.Services;
using NUnit.Framework;
using NUnit.Framework.Legacy;

namespace NN.Eva.NUnitTest
{
    /// <summary>
    /// The library does not change the priority of the host process; the obsolete overloads change it
    /// for the time of the call only (10.3)
    /// </summary>
    [NonParallelizable]
    public class UnitTestProcessPriority
    {
        private static ProcessPriorityClass GetPriority()
        {
            using (Process process = Process.GetCurrentProcess())
            {
                return process.PriorityClass;
            }
        }

        private static TrainingConfiguration CreateConfiguration()
        {
            return new TrainingConfiguration { StartIteration = 0, EndIteration = 1 };
        }

        [Test]
        public void Scope_SamePriority_NotChanged()
        {
            ProcessPriorityClass before = GetPriority();

            using (var scope = new ProcessPriorityScope(before))
            {
                ClassicAssert.IsFalse(scope.IsChanged);
            }

            ClassicAssert.AreEqual(before, GetPriority());
        }

        // Lowering is allowed everywhere, but raising it back needs rights on Linux and macOS:
        [Test, Platform("Win")]
        public void Scope_OtherPriority_RestoredAfter()
        {
            ProcessPriorityClass before = GetPriority();
            ProcessPriorityClass other = before == ProcessPriorityClass.BelowNormal ? ProcessPriorityClass.Normal : ProcessPriorityClass.BelowNormal;

            using (var scope = new ProcessPriorityScope(other))
            {
                ClassicAssert.IsTrue(scope.IsChanged);
                ClassicAssert.AreEqual(other, GetPriority());
            }

            ClassicAssert.AreEqual(before, GetPriority(), "Before, the priority was never restored");
        }

        [Test, Platform("Win")]
        public void ObsoleteTrain_PriorityRestoredAfter()
        {
            ProcessPriorityClass before = GetPriority();
            ProcessPriorityClass other = before == ProcessPriorityClass.BelowNormal ? ProcessPriorityClass.Normal : ProcessPriorityClass.BelowNormal;

            // Without a network the training fails at once, the priority is restored anyway:
#pragma warning disable CS0618 // The overload with processPriorityClass is obsolete
            new ServiceEvaNN().Train(CreateConfiguration(), false, other);
#pragma warning restore CS0618

            ClassicAssert.AreEqual(before, GetPriority());
        }

        [Test]
        public void Train_PriorityNotTouched()
        {
            ProcessPriorityClass before = GetPriority();

            // Before, the default ProcessPriorityClass.Normal reset a priority set by the application:
            new ServiceEvaNN().Train(CreateConfiguration());
            new ServiceEvaNN().Train(CreateConfiguration(), true, false, -1);

            ClassicAssert.AreEqual(before, GetPriority());
        }
    }
}
