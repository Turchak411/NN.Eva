using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;

namespace NN.Eva.Optimizers
{
    /// <summary>
    /// Optimizer: changes the values of the parameters by their gradients. The library has <see cref="Sgd"/> and
    /// <see cref="Adam"/>
    /// </summary>
    /// <remarks>
    /// <para>
    /// A step of training: the forward pass, the gradient of the loss, the backward pass, <see cref="Step"/>, then
    /// <see cref="Parameter.ZeroGradient"/> of each parameter. <see cref="Step"/> does not zero the gradients: they are
    /// accumulated until zeroed explicitly (docs/GENERATIVE_PLAN.md, 0.4), so several passes can come before one step.
    /// </para>
    /// <para>
    /// A step skips the parameters that are not trained: the frozen ones (<see cref="Parameter.Frozen"/>) and the
    /// buffers (<see cref="Parameter.Trainable"/> is false). Their values and the state of the optimizer for them
    /// do not change.
    /// </para>
    /// <para>
    /// An optimizer keeps its state for each parameter, for example the moments of <see cref="Adam"/>: one optimizer
    /// trains one set of parameters, and two models with their own steps, as a GAN, have two optimizers.
    /// An optimizer is not thread-safe.
    /// </para>
    /// <para>
    /// The interface does not change after 2.0. An optimizer that needs more than the gradients, for example the loss
    /// of the step for iRprop+ (docs/GENERATIVE_PLAN.md, 4.1), gets it by a new optional interface, which the trainer
    /// checks, as the new abilities of the layers (<see cref="Layers.ILayer"/>).
    /// </para>
    /// </remarks>
    public interface IOptimizer
    {
        /// <summary>
        /// The learning rate: the schedules change it between the steps. Finite and not negative. With 0 a step changes
        /// no value with a finite gradient, for example at the start of a warm-up, but the state of an optimizer, as the
        /// moments of Adam, changes. An infinite or NaN gradient gives NaN in its element with 0 as well, as in PyTorch:
        /// 0·∞ is NaN
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The value is negative, infinite or NaN</exception>
        double LearningRate { get; set; }

        /// <summary>
        /// Changes the values of the trained parameters by their gradients. The gradients do not change
        /// </summary>
        /// <param name="parameters">The parameters, each at most once; the frozen ones and the buffers are skipped</param>
        /// <exception cref="ArgumentNullException"><paramref name="parameters"/> is null</exception>
        /// <exception cref="ArgumentException">A parameter is null or is in the list twice. A call that throws
        /// changes nothing</exception>
        [SuppressMessage(
            "Naming",
            "CA1716:Identifiers should not match keywords",
            Justification = "Step is the name of the step of an optimizer in PyTorch, Keras and docs/IMPROVEMENTS.md; Visual Basic implements it as [Step]")]
        void Step(IReadOnlyList<Parameter> parameters);
    }
}
