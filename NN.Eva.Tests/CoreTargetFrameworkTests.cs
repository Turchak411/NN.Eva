using System.Reflection;
using System.Runtime.Versioning;
using NUnit.Framework;

namespace NN.Eva.Tests
{
    /// <summary>
    /// The tests run with the build of the core that was requested: net10.0 by default,
    /// netstandard2.0 with -p:CoreTargetFramework=netstandard2.0 (NN.Eva.Tests.csproj)
    /// </summary>
    public class CoreTargetFrameworkTests
    {
        [Test]
        public void LoadedCore_HasRequestedPlatform()
        {
#if CORE_NETSTANDARD2_0
            const string expected = ".NETStandard,Version=v2.0";
#else
            const string expected = ".NETCoreApp,Version=v10.0";
#endif

            string? platform = typeof(Shape).Assembly.GetCustomAttribute<TargetFrameworkAttribute>()?.FrameworkName;

            Assert.That(platform, Is.EqualTo(expected));
        }
    }
}
